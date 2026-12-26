"""Set-of-Mark (SoM) multimodal visual grounder for the Ego Cerebellum.

Draws crisp numbered bounding boxes (plus zoomed crop tiles for <40px objects) on live
RGB frames and sends one compact OpenAI-compatible ``/chat/completions`` vision request
to disambiguate generic or mismatched SAM 3 labels before ``dsh`` reads ``/ego/summary``,
``/ego/observe``, or ``/ego/query``.

Configured via environment variables. The grounder is disabled when
``STEWARD_VLM_BASE_URL`` is unset. ``STEWARD_VLM_REASONING_EFFORT`` accepts
``none`` or ``low`` (default). ``STEWARD_VLM_IMAGE_DETAIL`` accepts ``low``
or ``high`` (default). Fallback requests always use low image detail.
"""

from __future__ import annotations

import base64
import collections
import hashlib
import http.client
import io
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from steward.math3d import matrix_from_quat

GENERIC_AMBIGUOUS_CATEGORIES = frozenset({
    "object",
    "bottle",
    "can",
    "toy",
    "bowl",
    "cabinet_door",
    "button",
    "box",
    "cube",
    "block",
    "drawer",
    "drawer_face",
    "handle",
    "cup",
    "mug",
    "plate",
    "tray",
    "picture",
    "photo",
})

_BOX_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 225, 25),
    (0, 230, 255),
    (255, 80, 220),
    (80, 255, 110),
    (255, 145, 20),
    (255, 65, 65),
    (140, 175, 255),
    (255, 255, 255),
)

_MAX_CACHE_ENTRIES = 256
_SMALL_PX_THRESHOLD = 48
DEFAULT_MAX_BOXES = 8
DEFAULT_MAX_CROPS = 4
FALLBACK_MAX_BOXES = 5
FALLBACK_TIMEOUT_S = 8.0
_DRAWER_HINT_CATS = frozenset({"drawer", "drawer_front", "left_drawer", "right_drawer"})
_TRUSTED_STRUCTURAL_HINTS = frozenset({
    "drawer", "drawer_front", "left_drawer", "right_drawer",
    "cabinet", "lower_cabinet", "upper_cabinet", "cabinet_door",
    "door", "fridge", "refrigerator", "microwave", "oven",
    "basket", "table", "counter", "handle", "drawer_handle",
    "cabinet_handle", "door_handle", "button", "start_button",
})


@dataclass(frozen=True)
class VlmConfig:
    """Environment-driven configuration for the SoM VLM grounder."""

    base_url: str = ""
    api_key: str = "EMPTY"
    model: str = "deepseek-flash"
    timeout_s: float = 12.0
    budget_s: float = 0.0
    max_tokens: int = 8192
    reasoning_effort: str = "low"
    image_detail: str = "high"
    rescan_reasoning_effort: str = "low"
    stream: bool = False

    @classmethod
    def from_env(cls) -> "VlmConfig":
        """Load VLM settings from process environment variables."""
        base_url = os.environ.get("STEWARD_VLM_BASE_URL", "").strip()
        api_key = os.environ.get("STEWARD_VLM_API_KEY", "").strip() or "EMPTY"
        model = os.environ.get("STEWARD_VLM_MODEL", "").strip() or "deepseek-flash"
        raw_timeout = os.environ.get("STEWARD_VLM_TIMEOUT_S", "").strip()
        try:
            timeout_s = max(2.0, float(raw_timeout)) if raw_timeout else 12.0
        except ValueError:
            timeout_s = 12.0
        raw_budget = os.environ.get("STEWARD_VLM_BUDGET_S", "").strip()
        try:
            budget_s = max(2.0, float(raw_budget)) if raw_budget else 0.0
        except ValueError:
            budget_s = 0.0
        raw_max_tok = os.environ.get("STEWARD_VLM_MAX_TOKENS", "").strip()
        try:
            max_tokens = max(256, int(raw_max_tok)) if raw_max_tok else 8192
        except ValueError:
            max_tokens = 8192
        reasoning_effort = os.environ.get("STEWARD_VLM_REASONING_EFFORT", "low").strip().lower()
        rescan_effort = os.environ.get("STEWARD_VLM_RESCAN_REASONING_EFFORT", "low").strip().lower()
        image_detail = os.environ.get("STEWARD_VLM_IMAGE_DETAIL", "high").strip().lower()
        raw_stream = os.environ.get("STEWARD_VLM_STREAM", "").strip().lower()
        stream = raw_stream in ("1", "true", "yes", "on")
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_s=timeout_s,
            budget_s=budget_s,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort if reasoning_effort in ("none", "low") else "low",
            image_detail=image_detail if image_detail in ("low", "high") else "high",
            rescan_reasoning_effort=rescan_effort if rescan_effort in ("none", "low", "medium") else "low",
            stream=stream,
        )

    @property
    def enabled(self) -> bool:
        """Return True iff ``STEWARD_VLM_BASE_URL`` is configured."""
        return bool(self.base_url)

    @property
    def completions_url(self) -> str:
        """Normalize base URL to an OpenAI ``/chat/completions`` endpoint."""
        clean = self.base_url.rstrip("/")
        if clean.endswith("/chat/completions"):
            return clean
        return f"{clean}/chat/completions"


def compute_relative_size_ranks(
    items: list[tuple[str, str, tuple[float, float, float] | list[float]]],
) -> dict[str, dict[str, Any]]:
    """Compute purely geometric 3D size ranks within each multi-item category.

    ``items`` contains ``(entity_id, canonical_category, size_m)`` tuples.
    Returns ``entity_id -> {"rank": int, "count": int, "label": str, "descriptor": str, "footprint": str}``
    only when >=2 items in the same category exhibit meaningful 3D extent separation.
    """
    by_cat: dict[str, list[tuple[str, float, float, float, float, float, float]]] = {}
    for eid, raw_cat, sz in items:
        cat = str(raw_cat or "").strip().lower()
        if not cat or len(sz) < 3:
            continue
        dx = max(1e-4, float(sz[0]))
        dy = max(1e-4, float(sz[1]))
        dz = max(1e-4, float(sz[2]))
        vol = dx * dy * dz
        fp = dx * dy
        max_d = max(dx, dy, dz)
        by_cat.setdefault(cat, []).append((eid, vol, fp, max_d, dx, dy, dz))

    out: dict[str, dict[str, Any]] = {}
    for _cat, group in by_cat.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda row: (row[1], row[2], row[3], row[0]))
        vols = [row[1] for row in group]
        fps = [row[2] for row in group]
        max_ds = [row[3] for row in group]
        if (
            vols[-1] / max(vols[0], 1e-12) < 1.25
            and fps[-1] / max(fps[0], 1e-12) < 1.25
            and max_ds[-1] / max(max_ds[0], 1e-12) < 1.20
        ):
            continue

        # Cluster adjacent items within measurement tolerance into tiers so ties are never overstated.
        tiers: list[int] = [1]
        for idx in range(1, len(group)):
            distinct = (
                vols[idx] / max(vols[idx - 1], 1e-12) >= 1.12
                or fps[idx] / max(fps[idx - 1], 1e-12) >= 1.12
                or max_ds[idx] / max(max_ds[idx - 1], 1e-12) >= 1.10
            )
            tiers.append(tiers[-1] + (1 if distinct else 0))
        num_tiers = tiers[-1]
        if num_tiers < 2:
            continue

        n = len(group)
        all_distinct = (num_tiers == n)
        for idx, (eid, _v, _fp, _md, dx, dy, dz) in enumerate(group):
            rank = idx + 1 if all_distinct else tiers[idx]
            total = n if all_distinct else num_tiers
            if total == 2:
                label = "smaller" if rank == 1 else "larger"
            elif total == 3:
                label = ("smallest", "middle", "largest")[rank - 1]
            else:
                if rank == 1:
                    label = "smallest"
                elif rank == total:
                    label = "largest"
                else:
                    label = f"rank {rank}/{total}"
            fp_str = f"{dx:.2f}x{dy:.2f}m"
            out[eid] = {
                "rank": rank,
                "count": total,
                "label": label,
                "footprint": fp_str,
                "descriptor": f"{label} ({rank}/{total}), footprint={fp_str}, extent={dx:.2f}x{dy:.2f}x{dz:.2f}m",
            }
    return out


@dataclass(frozen=True)
class SomBox:
    """One tracked object projected into camera image coordinates for SoM annotation."""

    index: int
    entity_id: str
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in original image pixels
    category: str
    color: str
    size_m: tuple[float, float, float]
    confidence: float = 0.0
    prompts: tuple[str, ...] = ()
    border_clipped: bool = False
    near_robot_base: bool = False
    z_m: float | None = None
    range_m: float | None = None


@dataclass(frozen=True)
class VlmBoxAnnotation:
    """Structured VLM grounding label for one SoM box."""

    label: str
    color: str
    note: str


@dataclass(frozen=True)
class VlmGroundResult:
    """Result returned by :meth:`VlmGrounder.ground`."""

    annotations: dict[str, VlmBoxAnnotation]  # keyed by entity_id
    missing_prompts: tuple[str, ...] = ()
    cached: bool = False
    error: str | None = None
    prompt_tokens: int = 0
    attempts: int = 1
    deferred: bool = False


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        return max(1, int(right - left)), max(1, int(bottom - top))
    except AttributeError:
        return len(text) * 8, 12


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def project_points_bbox(
    points: np.ndarray | None,
    center: np.ndarray,
    size: np.ndarray,
    cam_pose: dict[str, Any],
    fovy_deg: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Project 3D object points (or bounding corners) into image pixel bounds ``(x0, y0, x1, y1)``."""
    if width <= 0 or height <= 0 or fovy_deg <= 1e-3:
        return None
    if points is not None and len(points) >= 3:
        pts = np.asarray(points, dtype=float)
    else:
        hx, hy, hz = float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        pts = np.array([
            [cx + sx * hx, cy + sy * hy, cz + sz * hz]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ], dtype=float)
    rot = matrix_from_quat(cam_pose["q"])
    origin = np.asarray(cam_pose["p"], dtype=float)
    local = (pts - origin) @ rot
    fwd = local[:, 0]
    valid = np.isfinite(fwd) & (fwd > 0.08)
    if int(valid.sum()) < 2:
        return None
    local = local[valid]
    fwd = local[:, 0]
    f = (float(height) / 2.0) / float(np.tan(np.radians(float(fovy_deg)) / 2.0))
    px_cx, px_cy = (float(width) - 1.0) / 2.0, (float(height) - 1.0) / 2.0
    u = px_cx - local[:, 1] * f / fwd
    v = px_cy - local[:, 2] * f / fwd
    x0 = max(0, min(width - 1, int(np.floor(float(np.min(u))))))
    x1 = max(0, min(width, int(np.ceil(float(np.max(u)))) + 1))
    y0 = max(0, min(height - 1, int(np.floor(float(np.min(v))))))
    y1 = max(0, min(height, int(np.ceil(float(np.max(v)))) + 1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return (x0, y0, x1, y1)


def should_trigger_vlm(
    objects: list[dict[str, Any]],
    requested_prompts: list[str] | tuple[str, ...],
    *,
    match_fn: Any = None,
    cfg: VlmConfig | None = None,
) -> bool:
    """Return True iff VLM grounding should run for the current perception frame."""
    conf = cfg or VlmConfig.from_env()
    if not conf.enabled or not objects:
        return False

    unmatched_prompt = False
    if requested_prompts:
        for prompt in requested_prompts:
            p_clean = str(prompt).strip()
            if not p_clean:
                continue
            if match_fn is not None:
                best = max((float(match_fn(o, p_clean)) for o in objects), default=0.0)
                if best < 0.45:
                    unmatched_prompt = True
                    break
            else:
                toks = {t for t in re.split(r"[\s_\-]+", p_clean.lower()) if t and t != "seen"}
                matched = False
                for obj in objects:
                    obj_cats = [str(obj.get("category") or "").lower(), *(str(p).lower() for p in obj.get("prompts") or ())]
                    if any(toks <= set(re.split(r"[\s_\-]+", oc)) for oc in obj_cats if oc):
                        matched = True
                        break
                if not matched:
                    unmatched_prompt = True
                    break
    if unmatched_prompt:
        return True

    # Avoid redundant VLM re-calls once all candidate objects are already grounded and prompts matched.
    if all(bool(o.get("vlmVerified")) for o in objects):
        return False

    if len(objects) >= 2:
        return True
    has_req_prompts = any(str(p).strip() for p in (requested_prompts or ()))
    if not has_req_prompts:
        # Sparse unprompted scene with a lone unverified detection: run VLM for grounding & discovery.
        return True
    lone = objects[0]
    lone_cat = str(lone.get("category") or "").strip().lower()
    if lone_cat in ("", "object", "unknown", "item", "thing"):
        return True
    raw_sz = lone.get("sizeM") if lone.get("sizeM") is not None else lone.get("size")
    if isinstance(raw_sz, (list, tuple, np.ndarray)) and len(raw_sz) >= 3:
        try:
            if max(float(raw_sz[0]), float(raw_sz[1]), float(raw_sz[2])) < 0.025:
                return True
        except (TypeError, ValueError):
            pass
    return False


def _apply_rot(img: Image.Image, rot_deg: int) -> Image.Image:
    deg = int(rot_deg) % 360
    trans = getattr(Image, "Transpose", Image)
    if deg == 90:
        return img.transpose(trans.ROTATE_90)
    if deg == 180:
        return img.transpose(trans.ROTATE_180)
    if deg == 270:
        return img.transpose(trans.ROTATE_270)
    return img


def _rotate_bbox(bbox: tuple[int, int, int, int], orig_w: int, orig_h: int, rot_deg: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    deg = int(rot_deg) % 360
    if deg == 90:
        return (y0, max(0, orig_w - x1), y1, max(0, orig_w - x0))
    if deg == 180:
        return (max(0, orig_w - x1), max(0, orig_h - y1), max(0, orig_w - x0), max(0, orig_h - y0))
    if deg == 270:
        return (max(0, orig_h - y1), x0, max(0, orig_h - y0), x1)
    return bbox


def _lift_shadows(raw_patch: Image.Image, *, mean_thresh: float = 110.0) -> Image.Image:
    """Boost dark foreground labels cleanly without overexposing bright highlights."""
    patch_arr = np.asarray(raw_patch, dtype=np.float32)
    if patch_arr.size == 0 or patch_arr.ndim != 3:
        return raw_patch
    fg_mask = patch_arr.max(axis=2) > 15.0
    fg = patch_arr[fg_mask] if fg_mask.any() else patch_arr.reshape(-1, 3)
    mean_l = float(fg.mean())
    hi = float(np.percentile(fg, 96.0))
    if mean_l < mean_thresh and hi > 18.0:
        gamma = 0.60 if mean_l < 75.0 else 0.76
        scale = min(2.2, max(1.0, 224.0 / max(25.0, 255.0 * ((hi / 255.0) ** gamma))))
        lifted = np.clip(((patch_arr / 255.0) ** gamma) * 255.0 * scale, 0.0, 255.0)
        return Image.fromarray(lifted.astype(np.uint8))
    return raw_patch


def _draw_som_panel(
    rgb: np.ndarray,
    boxes: list[SomBox],
    *,
    small_px_thresh: int = _SMALL_PX_THRESHOLD,
    max_crops: int = DEFAULT_MAX_CROPS,
    rot_deg: int = 0,
    crop_rot_by_id: dict[str, int] | None = None,
    exclude_box_ids: set[str] | None = None,
    title: str | None = None,
    min_canvas_dim: int = 512,
    max_canvas_dim: int = 512,
) -> Image.Image:
    """Render one annotated camera panel with tight unoccluded zoomed crops."""
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    raw_h, raw_w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    base_raw = Image.fromarray(rgb_u8)
    deg = int(rot_deg) % 360
    base_img = _apply_rot(base_raw, deg)
    orig_w, orig_h = base_img.size
    low_res = max(orig_w, orig_h) <= 160
    eff_small_px = max(small_px_thresh, 64) if (low_res and small_px_thresh == _SMALL_PX_THRESHOLD) else small_px_thresh
    # Lift severely underlit overview frames slightly while cropping zoom tiles from unlifted base_img.
    overview_img = _lift_shadows(base_img, mean_thresh=58.0)

    active_boxes: list[SomBox] = []
    for box in boxes:
        if exclude_box_ids and box.entity_id in exclude_box_ids:
            continue
        rb = _rotate_bbox(box.bbox, raw_w, raw_h, deg)
        active_boxes.append(SomBox(
            index=box.index,
            entity_id=box.entity_id,
            bbox=rb,
            category=box.category,
            color=box.color,
            size_m=box.size_m,
            confidence=box.confidence,
            prompts=box.prompts,
            border_clipped=box.border_clipped,
            near_robot_base=box.near_robot_base,
            z_m=box.z_m,
            range_m=box.range_m,
        ))

    scale = 1.0
    max_orig = max(1, max(orig_w, orig_h))
    if max_orig < min_canvas_dim:
        scale = min(4.0, float(min_canvas_dim) / max_orig)
    elif max_canvas_dim > 0 and max_orig > max_canvas_dim:
        scale = float(max_canvas_dim) / max_orig
    canvas_w = max(1, int(round(orig_w * scale)))
    canvas_h = max(1, int(round(orig_h * scale)))
    if abs(scale - 1.0) > 0.05:
        canvas = overview_img.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
    else:
        canvas = overview_img.copy()

    draw = ImageDraw.Draw(canvas)
    font = _load_font(12 if orig_w <= 160 else 14)
    thin_mode = max(orig_w, orig_h) <= 200
    outer_w = 2 if thin_mode else 3
    inner_w = 1 if thin_mode else 2
    placed_labels: list[tuple[int, int, int, int]] = []
    small_boxes: list[SomBox] = []

    title_h = 0
    if title:
        title_h = 20
        titled = Image.new("RGB", (canvas_w, canvas_h + title_h), (24, 28, 34))
        titled.paste(canvas, (0, title_h))
        tdraw = ImageDraw.Draw(titled)
        tdraw.text((8, 3), title, fill=(230, 235, 245), font=_load_font(12))
        canvas = titled
        draw = ImageDraw.Draw(canvas)
        canvas_h += title_h

    for box in active_boxes:
        col = _BOX_PALETTE[(box.index - 1) % len(_BOX_PALETTE)]
        x0, y0, x1, y1 = box.bbox
        if (x1 - x0) < eff_small_px or (y1 - y0) < eff_small_px:
            small_boxes.append(box)
        sx0 = max(0, min(canvas_w - 2, int(round(x0 * scale))))
        sy0 = max(title_h, min(canvas_h - 2, title_h + int(round(y0 * scale))))
        sx1 = max(sx0 + 1, min(canvas_w - 1, int(round(x1 * scale))))
        sy1 = max(sy0 + 1, min(canvas_h - 1, title_h + int(round(y1 * scale))))

        draw.rectangle(
            [max(0, sx0 - 1), max(title_h, sy0 - 1), min(canvas_w - 1, sx1 + 1), min(canvas_h - 1, sy1 + 1)],
            outline=(0, 0, 0),
            width=outer_w,
        )
        draw.rectangle([sx0, sy0, sx1, sy1], outline=col, width=inner_w)

        tag = f"{box.index}"
        tw, th = _text_size(draw, tag, font)
        pad_x, pad_y = 3, 1
        bw, bh = tw + 2 * pad_x, th + 2 * pad_y
        lx = max(0, min(canvas_w - bw, sx0))
        ly = max(title_h, sy0 - bh - 1) if sy0 >= title_h + bh + 1 else min(canvas_h - bh, sy1 + 1)
        for _ in range(8):
            cand = (lx, ly, lx + bw, ly + bh)
            if not any(_rects_overlap(cand, prev) for prev in placed_labels):
                break
            if lx + bw + 2 <= canvas_w - bw:
                lx += bw + 2
            elif ly + bh + 2 <= canvas_h - bh:
                ly += bh + 2
            else:
                break
        placed_labels.append((lx, ly, lx + bw, ly + bh))
        draw.rectangle([lx, ly, lx + bw, ly + bh], fill=(15, 15, 18), outline=col, width=1)
        draw.text((lx + pad_x, ly + pad_y - 1), tag, fill=col, font=font)

    if small_boxes and max_crops > 0:
        small_boxes.sort(
            key=lambda b: (
                0 if (str(b.category or "").strip().lower() in GENERIC_AMBIGUOUS_CATEGORIES or float(b.confidence) < 0.55) else 1,
                max(1, (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])),
                b.index,
            )
        )
        crops = small_boxes[:max_crops]
        tile_sz = 120
        gap = 8
        cols = min(3, max(1, canvas_w // (tile_sz + gap)))
        rows = (len(crops) + cols - 1) // cols
        header_h = 22
        strip_w = max(canvas_w, cols * (tile_sz + gap) + gap)
        strip_h = header_h + rows * (tile_sz + gap) + gap
        combined = Image.new("RGB", (strip_w, canvas_h + strip_h), (20, 22, 26))
        combined.paste(canvas, (0, 0))
        cdraw = ImageDraw.Draw(combined)
        hfont = _load_font(12)
        cdraw.rectangle([0, canvas_h, strip_w, canvas_h + header_h], fill=(34, 38, 46))
        cdraw.text((8, canvas_h + 4), f"UNOCCLUDED ZOOM CROPS (<{eff_small_px}px):", fill=(225, 232, 240), font=hfont)

        for k, box in enumerate(crops):
            x0, y0, x1, y1 = box.bbox
            bw_orig = max(1, x1 - x0)
            bh_orig = max(1, y1 - y0)
            # Pad each axis independently so tall narrow objects do not bleed onto adjacent horizontal items.
            px_pad = max(2, min(5, int(0.14 * bw_orig))) if low_res else max(8, min(22, int(0.28 * bw_orig)))
            py_pad = max(2, min(5, int(0.14 * bh_orig))) if low_res else max(8, min(22, int(0.28 * bh_orig)))
            cx0 = max(0, x0 - px_pad)
            cy0 = max(0, y0 - py_pad)
            cx1 = min(orig_w, x1 + px_pad)
            cy1 = min(orig_h, y1 + py_pad)
            raw_patch = base_img.crop((cx0, cy0, max(cx0 + 1, cx1), max(cy0 + 1, cy1)))
            if crop_rot_by_id:
                c_deg = (int(crop_rot_by_id.get(box.entity_id, 0)) - deg) % 360
                if c_deg:
                    raw_patch = _apply_rot(raw_patch, c_deg)
            raw_patch = _lift_shadows(raw_patch)
            patch = raw_patch.resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
            r_idx, c_idx = divmod(k, cols)
            px = gap + c_idx * (tile_sz + gap)
            py = canvas_h + header_h + gap + r_idx * (tile_sz + gap)
            combined.paste(patch, (px, py))
            col = _BOX_PALETTE[(box.index - 1) % len(_BOX_PALETTE)]
            cdraw.rectangle([px - 1, py - 1, px + tile_sz, py + tile_sz], outline=col, width=2)
            tag = f"{box.index}"
            tw, th = _text_size(cdraw, tag, font)
            cdraw.rectangle([px, py, px + tw + 6, py + th + 3], fill=(15, 15, 18), outline=col, width=1)
            cdraw.text((px + 3, py + 1), tag, fill=col, font=font)
        canvas = combined

    return canvas


def render_som_image(
    rgb: np.ndarray,
    boxes: list[SomBox],
    *,
    small_px_thresh: int = _SMALL_PX_THRESHOLD,
    max_crops: int = DEFAULT_MAX_CROPS,
    secondary_views: list[tuple[Any, ...]] | None = None,
    occluded_in_primary: set[str] | None = None,
    primary_rot_deg: int = 0,
    crop_rot_by_id: dict[str, int] | None = None,
) -> bytes:
    """Render thin Set-of-Mark boxes, tight upright zoomed crops, and optional secondary camera views."""
    primary_panel = _draw_som_panel(
        rgb,
        boxes,
        small_px_thresh=small_px_thresh,
        max_crops=max_crops,
        rot_deg=primary_rot_deg,
        crop_rot_by_id=crop_rot_by_id,
        exclude_box_ids=occluded_in_primary,
    )
    panels: list[Image.Image] = [primary_panel]

    if secondary_views:
        for view in secondary_views:
            if len(view) == 3:
                v_name, v_rgb, v_boxes = view
                v_rot, v_crop_rots = 0, None
            elif len(view) == 4:
                v_name, v_rgb, v_boxes, v_rot = view
                v_crop_rots = None
            else:
                v_name, v_rgb, v_boxes, v_rot, v_crop_rots = view[:5]
            if not v_boxes:
                continue
            panels.append(_draw_som_panel(
                v_rgb,
                v_boxes,
                small_px_thresh=small_px_thresh,
                max_crops=min(max_crops, len(v_boxes)),
                rot_deg=int(v_rot or 0),
                crop_rot_by_id=v_crop_rots,
                title=f"CLOSEUP VIEW ({v_name}):",
                min_canvas_dim=384,
                max_canvas_dim=384,
            ))

    if len(panels) == 1:
        canvas = panels[0]
    else:
        sep = 4
        out_w = max(im.width for im in panels)
        out_h = sum(im.height for im in panels) + sep * (len(panels) - 1)
        canvas = Image.new("RGB", (out_w, out_h), (20, 22, 26))
        y_off = 0
        for im in panels:
            canvas.paste(im, (0, y_off))
            y_off += im.height + sep

    out_buf = io.BytesIO()
    canvas.save(out_buf, format="JPEG", quality=75, optimize=True)
    return out_buf.getvalue()


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = str(raw_text or "").strip()
    if not text:
        return None
    # Remove markdown code fences if wrapped
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        cand = fenced.group(1).strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    return None


def _parse_chat_completion_response(raw_bytes: bytes) -> tuple[str, int]:
    """Extract completion text and reported ``prompt_tokens`` (or 0 if omitted)."""
    raw_str = raw_bytes.decode("utf-8", errors="replace").strip()
    if not raw_str:
        return "", 0
    if raw_str.startswith("{"):
        payload = json.loads(raw_str)
        ptok = int((payload.get("usage") or {}).get("prompt_tokens") or 0)
        choices = payload.get("choices") or []
        if not choices:
            return "", ptok
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
        if content:
            return content, ptok
        return str(msg.get("reasoning_content") or "").strip(), ptok

    # Handle SSE stream defensively if an upstream proxy streams anyway
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    ptok = 0
    for line in raw_str.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data_s = line[5:].strip()
        if not data_s or data_s == "[DONE]":
            continue
        try:
            chunk = json.loads(data_s)
        except ValueError:
            continue
        if isinstance(chunk.get("usage"), dict) and chunk["usage"].get("prompt_tokens"):
            ptok = int(chunk["usage"]["prompt_tokens"])
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        if delta.get("content"):
            content_parts.append(str(delta["content"]))
        if delta.get("reasoning_content"):
            reasoning_parts.append(str(delta["reasoning_content"]))
    return ("".join(content_parts) or "".join(reasoning_parts)).strip(), ptok


def _parse_chat_completion_text(raw_bytes: bytes) -> str:
    return _parse_chat_completion_response(raw_bytes)[0]


def parse_vlm_response(
    raw_text: str,
    boxes: list[SomBox],
) -> tuple[dict[str, VlmBoxAnnotation], tuple[str, ...]]:
    """Parse VLM JSON into ``entity_id -> VlmBoxAnnotation`` plus optional missing prompts."""
    parsed = _extract_json_object(raw_text)
    box_map_source: dict[str, Any] = {}
    if parsed is not None:
        raw_boxes = parsed.get("boxes")
        cand_map = raw_boxes if isinstance(raw_boxes, dict) else parsed
        if any(re.search(r"^(?:box_)?\d+$", str(k).strip(), re.IGNORECASE) for k in cand_map):
            box_map_source = cand_map
    if not box_map_source:
        # Recover complete per-box entries if response truncated cleanly before the outer closing brace.
        text = str(raw_text or "")
        decoder = json.JSONDecoder()
        for m_ent in re.finditer(r'"((?:box_)?\d+)"\s*:\s*', text):
            try:
                val, _ = decoder.raw_decode(text[m_ent.end() :])
            except ValueError:
                continue
            if isinstance(val, str) and val.lstrip().startswith("{"):
                try:
                    val = json.loads(val)
                except ValueError:
                    continue
            if isinstance(val, dict) and "label" in val:
                box_map_source[m_ent.group(1)] = val
        if not box_map_source and parsed is None:
            return {}, ()

    idx_to_eid = {box.index: box.entity_id for box in boxes}
    annotations: dict[str, VlmBoxAnnotation] = {}

    for raw_k, raw_v in box_map_source.items():
        if isinstance(raw_v, str) and raw_v.lstrip().startswith("{"):
            try:
                raw_v = json.loads(raw_v)
            except ValueError:
                continue
        m = re.search(r"(\d+)", str(raw_k))
        if not m:
            continue
        idx = int(m.group(1))
        eid = idx_to_eid.get(idx)
        if eid is None:
            continue
        if isinstance(raw_v, str):
            s_val = raw_v.strip()
            if not s_val:
                continue
            m_lbl = re.match(r"^([^()]+?)\s*\(([^()]+)\)\s*$", s_val)
            if m_lbl:
                label = m_lbl.group(1).strip()
                color = m_lbl.group(2).strip().lower()
            else:
                label = s_val
                color = "gray"
            note = ""
        elif isinstance(raw_v, dict):
            label = str(raw_v.get("label") or "").strip()
            color = str(raw_v.get("color") or "").strip().lower()
            note = str(raw_v.get("note") or "").strip()
        else:
            continue
        if not label or (label.startswith("<") and label.endswith(">")):
            continue
        if color.startswith("<") and color.endswith(">"):
            color = "gray"
        if note.startswith("<") and note.endswith(">"):
            note = ""
        annotations[eid] = VlmBoxAnnotation(
            label=label[:64],
            color=color[:32] or "gray",
            note=note[:96],
        )

    raw_missing = (parsed.get("_missing_prompts") or parsed.get("missing_prompts") or []) if parsed else []
    missing: list[str] = []
    if isinstance(raw_missing, list):
        for item in raw_missing:
            s = str(item).strip()
            if s and len(s) <= 40 and s not in missing:
                missing.append(s)
            if len(missing) >= 4:
                break
    return annotations, tuple(missing)


def _is_timeout_exc(exc: Exception) -> bool:
    """Return True if ``exc`` represents a request/socket timeout."""
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError):
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            return True
        if "timed out" in str(exc).lower():
            return True
    return "timed out" in str(exc).lower() or "timeout" in type(exc).__name__.lower()


class _DeadlineFp:
    """Wrap an HTTPResponse.fp buffered stream so every underlying read1() enforces an absolute deadline."""

    def __init__(self, orig_fp: Any, deadline: float, tighten_fn: Any) -> None:
        self._fp = orig_fp
        self._deadline = float(deadline)
        self._tighten = tighten_fn
        self._buf = bytearray()

    def _fill(self, n: int = 4096) -> bytes:
        rem = self._deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("VLM response read exceeded request deadline")
        self._tighten(rem)
        chunk = self._fp.read1(max(1, int(n)))
        if time.monotonic() > self._deadline:
            raise TimeoutError("VLM response read exceeded request deadline")
        return chunk

    def read1(self, n: int = -1) -> bytes:
        if self._buf:
            if n is None or n < 0 or n >= len(self._buf):
                out = bytes(self._buf)
                self._buf.clear()
                return out
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out
        want = 4096 if (n is None or n < 0) else min(int(n), 4096)
        return self._fill(want)

    def read(self, n: int = -1) -> bytes:
        out = bytearray()
        if n is None or n < 0:
            if self._buf:
                out.extend(self._buf)
                self._buf.clear()
            while True:
                chunk = self._fill(4096)
                if not chunk:
                    break
                out.extend(chunk)
            return bytes(out)
        remaining = int(n)
        if remaining <= 0:
            return b""
        if self._buf:
            take = min(remaining, len(self._buf))
            out.extend(self._buf[:take])
            del self._buf[:take]
            remaining -= take
        while remaining > 0:
            chunk = self._fill(min(remaining, 4096))
            if not chunk:
                break
            out.extend(chunk)
            remaining -= len(chunk)
        return bytes(out)

    def readinto(self, b: Any) -> int:
        data = self.read1(len(b))
        n = len(data)
        b[:n] = data
        return n

    def peek(self, size: int = 0) -> bytes:
        if self._buf:
            return bytes(self._buf)
        chunk = self._fill(max(1, int(size)) if size and size > 0 else 4096)
        if chunk:
            self._buf.extend(chunk)
        return bytes(self._buf)

    def readline(self, limit: int = -1) -> bytes:
        max_len = None if (limit is None or limit < 0) else int(limit)
        while True:
            search_end = len(self._buf) if max_len is None else min(len(self._buf), max_len)
            nl = self._buf.find(b"\n", 0, search_end)
            if nl >= 0:
                out = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return out
            if max_len is not None and len(self._buf) >= max_len:
                out = bytes(self._buf[:max_len])
                del self._buf[:max_len]
                return out
            chunk = self._fill(4096)
            if not chunk:
                out = bytes(self._buf)
                self._buf.clear()
                return out
            self._buf.extend(chunk)

    def flush(self) -> None:
        if hasattr(self._fp, "flush"):
            self._fp.flush()

    def close(self) -> None:
        if hasattr(self._fp, "close"):
            self._fp.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fp, name)


class VlmGrounder:
    """Thread-safe Set-of-Mark VLM grounder with deterministic scene+prompt+box caching."""

    def __init__(self, transport: Any = None):
        self._lock = threading.Lock()
        self._cache: dict[
            tuple[str, str, tuple[str, ...], tuple[tuple[int, int, int, int], ...]],
            VlmGroundResult,
        ] = {}
        self._frame_cache: dict[
            tuple[str, str, tuple[tuple[int, int, int, int], ...]],
            tuple[set[str], VlmGroundResult],
        ] = {}
        self._transport = transport

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._frame_cache.clear()

    @staticmethod
    def _tighten_resp_socket_timeout(resp: Any, rem: float) -> None:
        """Tighten underlying socket timeout on an HTTPResponse before reading body chunks."""
        timeout = max(0.001, float(rem))
        for attr_chain in (
            ("fp", "raw", "_sock"),
            ("fp", "raw"),
            ("raw", "_fp", "fp", "raw", "_sock"),
            ("raw", "_fp", "fp", "raw"),
            ("fp", "_sock"),
            ("fp",),
            ("_sock",),
        ):
            cur = resp
            for attr in attr_chain:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            if cur is not None and callable(getattr(cur, "settimeout", None)):
                try:
                    cur.settimeout(timeout)
                except OSError:
                    pass
                return
        if callable(getattr(resp, "settimeout", None)):
            try:
                resp.settimeout(timeout)
            except OSError:
                pass

    def _default_post(self, url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> bytes:
        req_budget = max(0.05, float(timeout_s))
        deadline = time.monotonic() + req_budget
        last_exc: Exception | None = None
        for attempt in range(4):
            rem = deadline - time.monotonic()
            if rem <= 0.05:
                if last_exc is None:
                    last_exc = TimeoutError("VLM request deadline exceeded")
                break
            if rem <= 0.5 and attempt > 0:
                break
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            retry_after: float | None = None
            try:
                sock_timeout = max(0.05, min(req_budget, rem))
                with urllib.request.urlopen(req, timeout=sock_timeout) as resp:
                    orig_fp = getattr(resp, "fp", None)
                    if orig_fp is not None and callable(getattr(orig_fp, "read1", None)):
                        resp.fp = _DeadlineFp(
                            orig_fp,
                            deadline,
                            lambda rem_s, _r=resp: self._tighten_resp_socket_timeout(_r, rem_s),
                        )
                    ctype = str(resp.headers.get("Content-Type") or "").lower()
                    if "text/event-stream" in ctype:
                        chunks: list[bytes] = []
                        while True:
                            rem_read = deadline - time.monotonic()
                            if rem_read <= 0.0:
                                raise TimeoutError("VLM request deadline exceeded before SSE read")
                            self._tighten_resp_socket_timeout(resp, rem_read)
                            line = resp.readline()
                            if time.monotonic() > deadline:
                                raise TimeoutError("SSE stream exceeded VLM request deadline")
                            if not line:
                                break
                            chunks.append(line)
                            if line.strip() == b"data: [DONE]":
                                break
                        return b"".join(chunks)
                    rem_read = deadline - time.monotonic()
                    if rem_read <= 0.0:
                        raise TimeoutError("VLM request deadline exceeded before response read")
                    self._tighten_resp_socket_timeout(resp, rem_read)
                    payload = resp.read()
                    if time.monotonic() > deadline:
                        raise TimeoutError("VLM response body read exceeded request deadline")
                    return payload
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in (429, 500, 502, 503, 504) or attempt >= 3:
                    raise
                raw_ra = exc.headers.get("Retry-After") if exc.headers else None
                if raw_ra:
                    try:
                        retry_after = max(0.2, min(8.0, float(raw_ra)))
                    except ValueError:
                        retry_after = None
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt >= 3:
                    raise
            delay = retry_after if retry_after is not None else min(
                4.0, (0.8 * (2 ** attempt)) + random.uniform(0.0, 0.4)
            )
            if time.monotonic() + delay + 0.5 >= deadline:
                break
            time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def ground(
        self,
        rgb: np.ndarray,
        boxes: list[SomBox],
        requested_prompts: list[str] | tuple[str, ...],
        *,
        cfg: VlmConfig | None = None,
        reasoning_effort: str | None = None,
        secondary_views: list[tuple[Any, ...]] | None = None,
        occluded_in_primary: set[str] | None = None,
        primary_rot_deg: int = 0,
        crop_rot_by_id: dict[str, int] | None = None,
        timeout_s: float | None = None,
        deadline: float | None = None,
        max_boxes: int = DEFAULT_MAX_BOXES,
        max_crops: int = DEFAULT_MAX_CROPS,
    ) -> VlmGroundResult:
        """Ground boxes via a cached VLM query using the override effort or the configured default."""
        conf = cfg or VlmConfig.from_env()
        effort = conf.reasoning_effort if reasoning_effort is None else reasoning_effort
        if not conf.enabled or not boxes:
            return VlmGroundResult(annotations={})

        eff_max_boxes = max(1, int(max_boxes)) if max_boxes is not None else DEFAULT_MAX_BOXES
        eff_max_crops = max(0, int(max_crops)) if max_crops is not None else DEFAULT_MAX_CROPS
        if len(boxes) > eff_max_boxes:
            boxes = list(boxes[:eff_max_boxes])
            if secondary_views:
                kept_eids = {b.entity_id for b in boxes}
                filtered_sec: list[tuple[Any, ...]] = []
                for view in secondary_views:
                    f_boxes = [b for b in view[2] if b.entity_id in kept_eids]
                    if f_boxes:
                        filtered_sec.append((view[0], view[1], f_boxes, *view[3:]))
                secondary_views = filtered_sec or None

        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        hasher = hashlib.sha256(rgb_u8.tobytes())
        if secondary_views:
            for view in secondary_views:
                v_name = str(view[0])
                v_rgb = np.ascontiguousarray(view[1], dtype=np.uint8)
                v_boxes = view[2]
                hasher.update(v_name.encode("utf-8"))
                hasher.update(v_rgb.tobytes())
                hasher.update(repr(tuple(b.bbox for b in v_boxes)).encode("utf-8"))
        if occluded_in_primary:
            hasher.update(repr(tuple(sorted(occluded_in_primary))).encode("utf-8"))
        if primary_rot_deg:
            hasher.update(str(int(primary_rot_deg)).encode("utf-8"))
        image_sha256 = hasher.hexdigest()
        sorted_prompts = tuple(sorted({str(p).strip().lower() for p in requested_prompts if str(p).strip()}))
        box_coords = tuple(box.bbox for box in boxes)
        cache_key = (image_sha256, effort, conf.image_detail, sorted_prompts, box_coords)
        frame_key = (image_sha256, effort, conf.image_detail, box_coords)

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is None:
                f_entry = self._frame_cache.get(frame_key)
                if f_entry is not None:
                    seen_prompts, f_res = f_entry
                    if set(sorted_prompts) <= seen_prompts:
                        cached = f_res
        if cached is not None:
            return VlmGroundResult(
                annotations=dict(cached.annotations),
                missing_prompts=cached.missing_prompts,
                cached=True,
                error=cached.error,
                prompt_tokens=cached.prompt_tokens,
                attempts=cached.attempts,
            )

        try:
            def _encode_panel_url(panel: Image.Image) -> str:
                buf = io.BytesIO()
                panel.save(buf, format="JPEG", quality=75, optimize=True)
                return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {conf.api_key}",
            }
            sender = self._transport or self._default_post
            img_h, img_w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
            prompt_line = ", ".join(sorted_prompts) if sorted_prompts else "(none)"

            def _send_ground_once(
                req_boxes: list[SomBox],
                req_sec_views: list[tuple[Any, ...]] | None,
                req_max_crops: int,
                req_timeout_s: float,
                *,
                abs_deadline: float,
                compact_dim: int = 512,
                is_fallback: bool = False,
            ) -> tuple[dict[str, VlmBoxAnnotation], tuple[str, ...], int, int, Exception | None]:
                sec_panels: list[Image.Image] = []
                sec_eids: set[str] = set()
                if req_sec_views:
                    for view in req_sec_views:
                        if len(view) == 3:
                            v_name, v_rgb, v_boxes = view
                            v_rot, v_crop_rots = 0, None
                        elif len(view) == 4:
                            v_name, v_rgb, v_boxes, v_rot = view
                            v_crop_rots = None
                        else:
                            v_name, v_rgb, v_boxes, v_rot, v_crop_rots = view[:5]
                        if not v_boxes:
                            continue
                        sec_eids.update(b.entity_id for b in v_boxes)
                        sec_panels.append(_draw_som_panel(
                            v_rgb,
                            v_boxes,
                            max_crops=min(req_max_crops, len(v_boxes)),
                            rot_deg=int(v_rot or 0),
                            crop_rot_by_id=v_crop_rots,
                            title=f"CLOSEUP VIEW ({v_name}):",
                            min_canvas_dim=384,
                            max_canvas_dim=384,
                        ))

                primary_panel = _draw_som_panel(
                    rgb_u8,
                    req_boxes,
                    max_crops=req_max_crops,
                    rot_deg=primary_rot_deg,
                    crop_rot_by_id=crop_rot_by_id,
                    exclude_box_ids=occluded_in_primary if sec_panels else None,
                    title="MAIN VIEW:" if sec_panels else None,
                    min_canvas_dim=compact_dim,
                    max_canvas_dim=compact_dim,
                )
                if sec_panels:
                    # Side-by-side 1:1 composite preserves ~550+ high-res visual tokens in one image.
                    sep = 6
                    sec_stack = sec_panels[0]
                    if len(sec_panels) > 1:
                        sh = sum(im.height for im in sec_panels) + sep * (len(sec_panels) - 1)
                        sw = max(im.width for im in sec_panels)
                        sec_stack = Image.new("RGB", (sw, sh), (20, 22, 26))
                        yo = 0
                        for im in sec_panels:
                            sec_stack.paste(im, (0, yo))
                            yo += im.height + sep
                    out_w = primary_panel.width + sep + sec_stack.width
                    out_h = max(primary_panel.height, sec_stack.height)
                    combined_panel = Image.new("RGB", (out_w, out_h), (20, 22, 26))
                    combined_panel.paste(primary_panel, (0, 0))
                    combined_panel.paste(sec_stack, (primary_panel.width + sep, 0))
                else:
                    combined_panel = primary_panel

                effective_detail = conf.image_detail
                image_contents: list[dict[str, Any]] = [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _encode_panel_url(combined_panel),
                            "detail": effective_detail,
                        },
                    }
                ]
                occ_set = (occluded_in_primary or set()) if sec_panels else set()
                rank_items = [
                    (b.entity_id, str(b.category or "").strip().lower(), b.size_m)
                    for b in req_boxes
                    if len(b.size_m) >= 3 and max(float(b.size_m[0]), float(b.size_m[1])) < 0.45
                ]
                size_ranks = compute_relative_size_ranks(rank_items)
                box_lines = []
                for b in req_boxes:
                    line = f"[{b.index}] size_m={[round(v, 3) for v in b.size_m]}"
                    if b.z_m is not None or b.range_m is not None:
                        cx_norm = round(0.5 * float(b.bbox[0] + b.bbox[2]) / max(1, img_w), 2)
                        cy_norm = round(0.5 * float(b.bbox[1] + b.bbox[3]) / max(1, img_h), 2)
                        line += f", img_xy=[{cx_norm:.2f}, {cy_norm:.2f}]"
                    if b.z_m is not None:
                        line += f", z_m={float(b.z_m):.2f}"
                    if b.range_m is not None:
                        line += f", range_m={float(b.range_m):.2f}"
                    dx_m, dy_m, dz_m = (float(v) for v in b.size_m)
                    max_xy_m, min_xy_m = max(dx_m, dy_m), min(dx_m, dy_m)
                    hint_trusted = b.category in _TRUSTED_STRUCTURAL_HINTS
                    if hint_trusted and b.category in _DRAWER_HINT_CATS:
                        hint_trusted = (0.022 <= min_xy_m and max_xy_m <= 0.42 and dz_m <= 0.35)
                    elif hint_trusted and b.category in ("cabinet", "lower_cabinet", "upper_cabinet"):
                        hint_trusted = (min_xy_m >= 0.04)
                    if hint_trusted:
                        line += f", hint={b.category}"
                    sr = size_ranks.get(b.entity_id)
                    if sr is not None:
                        line += f", size_rank={sr['rank']}/{sr['count']} ({sr['label']})"
                    if b.near_robot_base:
                        line += ", near_robot_base=true"
                    tags: list[str] = []
                    if b.entity_id in occ_set:
                        tags.append("occluded_in_main")
                    if b.entity_id in sec_eids:
                        tags.append("in_closeup_view")
                    if tags:
                        line += ", view=" + "+".join(tags)
                    box_lines.append(line)
                has_sec = bool(sec_panels)
                img_intro = (
                    "Identify each numbered Set-of-Mark box using BOTH LEFT MAIN VIEW and RIGHT CLOSEUP VIEW (overhead wrist camera + zoom crops).\n"
                    if has_sec
                    else (
                        "Identify each numbered Set-of-Mark box using BOTH the overview and zoomed crop tiles.\n"
                        if req_max_crops > 0
                        else "Identify each numbered Set-of-Mark box directly from the overview image.\n"
                    )
                )
                if is_fallback:
                    fb_miss = (
                        "list any unboxed requested item, marker, or visible manipulable object/actuator (color+shape) in \"_missing_prompts\". "
                        if len(box_lines) <= 4
                        else "list any unboxed requested item/marker (color+shape) in \"_missing_prompts\". "
                    )
                    user_text = (
                        img_intro
                        + f"Requested prompts: {prompt_line}\n"
                        + "Boxes (size_m=[dx,dy,dz] m):\n"
                        + "\n".join(box_lines)
                        + "\nBe brief (<=40 words thought). Report each object's true name & real color (never the box outline color); "
                        + fb_miss
                        + "Return ONLY compact JSON, e.g. {\"boxes\":{\"1\":{\"label\":\"mug\",\"color\":\"white\",\"note\":\"ceramic mug\"}},\"_missing_prompts\":[]}."
                    )
                else:
                    rule4_text = (
                        "4) If any requested object, colored target/goal marker, or other visible unboxed manipulable object/actuator on the workspace is OUTSIDE all boxes, "
                        "list up to 4 concise color+shape descriptions (e.g. 'red target circle', 'black dial', 'green peg', 'small handle') in \"_missing_prompts\".\n"
                        if len(box_lines) <= 4
                        else "4) If any requested object or colored target/goal marker is visible OUTSIDE all boxes, list concise color+shape (e.g. 'red target circle', 'green sphere') in \"_missing_prompts\".\n"
                    )
                    user_text = (
                        img_intro
                        + f"Requested prompts: {prompt_line}\n"
                        + "Boxes (size_m=[dx,dy,dz] m):\n"
                        + "\n".join(box_lines)
                        + "\n\nRules (be brief in thought <=80 words; output JSON immediately):\n"
                        "1) Judge from box pixels/crops + 3D size_m & z_m (trust hint= when shown). Report the OBJECT's true color (NEVER box outline color). Treat geometry as corroboration only; if pixels and geometry remain ambiguous, leave the box unlabeled instead of guessing.\n"
                        "2) Geometry cues: flat dish (dz<=0.024, xy>=0.09)->'plate' (metal hotplate->'burner'/'tray'); small cup (min_xy<=0.11, dz<=0.085)->'measuring cup'/'cup' (NEVER tall 'knife block' dz>0.12); "
                        "standing can (0.045<=dz<=0.115, xy<0.085)->'can'; tall bottle/carton (dz>=0.115, xy<0.09)->bottle/carton; wide low dish (0.028<=dz<=0.095, xy>=0.07)->'bowl'/'black bowl'; "
                        "under-counter pull (dz<=0.32, z<1.10)->'drawer', upper/tall (dz>=0.38 or z>=1.20)->'cabinet door'/'upper cabinet', open shelf->'cabinet shelf', tall fridge panel->'open fridge door'/'closed fridge door', "
                        "woven container (xy>=0.13, dz>=0.09)->'basket'; near_robot_base->'robot base'/'robot gripper'. Do not infer open/closed state from size alone.\n"
                        "3) Match exact Requested prompt ONLY when 1 box clearly matches visually & geometrically (never repeat one brand; for 'left ...'/'right ...' peers use extreme img_xy[0]; for unmatched abstract goal/target/marker assign it to an isolated colored sphere/circle/disc/ring/pad). Keep 'note' consistent with 'size_rank'.\n"
                        + rule4_text
                        + "Return ONLY compact JSON: {\"boxes\":{\"1\":{\"label\":\"<noun>\",\"color\":\"<true color>\",\"note\":\"<2-3 word cue>\"}},\"_missing_prompts\":[]}."
                    )
                payload: dict[str, Any] = {
                    "model": conf.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a fast robotic visual grounder. Be brief in thought (under 80 words); output compact JSON immediately, zero prose.",
                        },
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": user_text}, *image_contents],
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": min(conf.max_tokens, 1024) if is_fallback else conf.max_tokens,
                    "stream": bool(conf.stream),
                    "reasoning_effort": effort,
                }
                raw_req = json.dumps(payload).encode("utf-8")
                sys_text = str(payload["messages"][0]["content"])
                est_tok = len(sys_text + " " + user_text) / 4.2
                lowres_max_tok = max(140.0, est_tok + 160.0)
                attempt_deadline = min(time.monotonic() + req_timeout_s, abs_deadline)
                best_annotations: dict[str, VlmBoxAnnotation] = {}
                best_missing: tuple[str, ...] = ()
                best_ptok = 0
                best_tries = 0
                last_exc: Exception | None = None
                max_vlm_tries = 10
                for vlm_try in range(1, max_vlm_tries + 1):
                    rem = attempt_deadline - time.monotonic()
                    if rem <= 0.05:
                        if last_exc is None and not best_annotations and not best_missing:
                            last_exc = TimeoutError("VLM caller deadline exceeded")
                        break
                    if vlm_try > 1 and (rem <= 1.0 or (rem <= 2.5 and (best_annotations or best_missing))):
                        break
                    if self._transport is not None and deadline is None and vlm_try == 1 and not is_fallback:
                        try_timeout = req_timeout_s
                    else:
                        try_timeout = min(req_timeout_s, rem)
                    try:
                        raw_resp = sender(conf.completions_url, headers, raw_req, try_timeout)
                    except (
                        urllib.error.URLError,
                        urllib.error.HTTPError,
                        http.client.HTTPException,
                        TimeoutError,
                        OSError,
                        ValueError,
                        KeyError,
                    ) as exc:
                        last_exc = exc
                        best_tries = max(best_tries, vlm_try)
                        break
                    if time.monotonic() > abs_deadline:
                        last_exc = TimeoutError("VLM caller deadline exceeded during response read")
                        best_tries = max(best_tries, vlm_try)
                        break
                    text, ptok = _parse_chat_completion_response(raw_resp)
                    annotations, missing_prompts = parse_vlm_response(text, req_boxes)
                    is_lowres = bool(effective_detail != "low" and ptok > 0 and ptok <= lowres_max_tok)
                    if annotations or missing_prompts:
                        if (not best_annotations and not best_missing) or not is_lowres:
                            best_annotations = annotations
                            best_missing = missing_prompts
                            best_ptok = ptok
                            best_tries = vlm_try
                    elif best_ptok == 0:
                        best_ptok = ptok
                        best_tries = vlm_try
                    if not is_lowres and (annotations or missing_prompts or ptok == 0):
                        break
                return best_annotations, best_missing, best_ptok, best_tries, last_exc

            eff_timeout_s = max(0.05, float(timeout_s)) if timeout_s is not None else max(0.05, float(conf.timeout_s))
            if timeout_s is not None:
                # Never expand an explicit caller timeout up to a larger configured budget_s.
                eff_budget_s = min(eff_timeout_s, float(conf.budget_s)) if float(conf.budget_s) > 0.0 else eff_timeout_s
            else:
                eff_budget_s = float(conf.budget_s) if float(conf.budget_s) > 0.0 else eff_timeout_s
            now_t = time.monotonic()
            call_deadline = now_t + eff_budget_s
            if deadline is not None:
                call_deadline = min(call_deadline, float(deadline))
            rem_total_s = max(0.0, call_deadline - now_t)
            if rem_total_s <= 0.05:
                return VlmGroundResult(annotations={}, error="TimeoutError: VLM caller deadline exceeded", attempts=0)
            # Reserve fallback budget on live HTTP only when total budget is large enough
            # not to starve the primary VLM call below typical live TTFT (~12-18s).
            if self._transport is None and rem_total_s >= 26.0:
                reserve_fb = min(12.0, rem_total_s - 18.0)
                primary_timeout_s = min(eff_timeout_s, rem_total_s - reserve_fb)
            else:
                primary_timeout_s = min(eff_timeout_s, rem_total_s)
            best_annotations, best_missing, best_ptok, best_tries, last_exc = _send_ground_once(
                boxes,
                secondary_views,
                eff_max_crops,
                primary_timeout_s,
                abs_deadline=call_deadline,
            )

            # Fast overview-only fallback retry on timeout: <=5 boxes, 0 zoom crops, no closeup panel, detail=low
            rem_after_primary = call_deadline - time.monotonic()
            min_fb_rem = 0.15 if self._transport is not None else 2.5
            can_fallback = rem_after_primary >= min_fb_rem
            has_heavier_primary = (len(boxes) > FALLBACK_MAX_BOXES or eff_max_crops > 0 or bool(secondary_views))
            if (
                not best_annotations
                and not best_missing
                and last_exc is not None
                and _is_timeout_exc(last_exc)
                and can_fallback
                and (has_heavier_primary or self._transport is None)
            ):
                fb_boxes = list(boxes[:FALLBACK_MAX_BOXES])
                fb_timeout_s = min(FALLBACK_TIMEOUT_S, eff_budget_s, rem_after_primary)
                fb_anns, fb_missing, fb_ptok, fb_tries, fb_exc = _send_ground_once(
                    fb_boxes,
                    None,
                    0,
                    fb_timeout_s,
                    abs_deadline=call_deadline,
                    compact_dim=384 if self._transport is None else 512,
                    is_fallback=(self._transport is None),
                )
                total_tries = max(1, best_tries) + max(1, fb_tries)
                if fb_anns or fb_missing:
                    best_annotations = fb_anns
                    best_missing = fb_missing
                    best_ptok = fb_ptok
                    best_tries = total_tries
                    last_exc = None
                elif fb_exc is not None:
                    best_tries = total_tries
                    last_exc = fb_exc

            if not best_annotations and not best_missing and last_exc is not None:
                return VlmGroundResult(
                    annotations={},
                    error=f"{type(last_exc).__name__}: {last_exc}",
                    attempts=max(1, best_tries),
                    deferred=True,
                )
            if time.monotonic() > call_deadline:
                return VlmGroundResult(
                    annotations={},
                    error="TimeoutError: VLM caller deadline exceeded",
                    attempts=max(1, best_tries),
                    deferred=True,
                )
            result = VlmGroundResult(
                annotations=best_annotations,
                missing_prompts=best_missing,
                cached=False,
                prompt_tokens=best_ptok,
                attempts=max(1, best_tries),
            )
            if best_annotations or best_missing:
                with self._lock:
                    if len(self._cache) >= _MAX_CACHE_ENTRIES:
                        self._cache.clear()
                    if len(self._frame_cache) >= _MAX_CACHE_ENTRIES:
                        self._frame_cache.clear()
                    self._cache[cache_key] = result
                    prev_f = self._frame_cache.get(frame_key)
                    merged_prompts = (set(prev_f[0]) if prev_f is not None else set()) | set(sorted_prompts)
                    self._frame_cache[frame_key] = (merged_prompts, result)
            return result
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
        ) as exc:
            return VlmGroundResult(annotations={}, error=f"{type(exc).__name__}: {exc}")
