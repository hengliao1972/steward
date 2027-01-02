"""Reusable Route-A VLM + SAM3 fusion helpers for Steward runtimes.

All network calls read configuration from :class:`steward.ego.vlm_grounder.VlmConfig`
(``STEWARD_VLM_BASE_URL``, ``STEWARD_VLM_API_KEY``, ``STEWARD_VLM_MODEL``,
``STEWARD_VLM_REASONING_EFFORT``, ``STEWARD_VLM_TIMEOUT_S``) and gracefully
no-op when ``STEWARD_VLM_BASE_URL`` is unset.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from steward.ego.vlm_grounder import VlmConfig

logger = logging.getLogger(__name__)

_TIER2_STOPWORDS = frozenset({
    "the", "and", "for", "with", "into", "onto", "from", "over", "under", "between",
    "next", "beside", "near", "behind", "front", "back", "left", "right", "top",
    "bottom", "middle", "center", "side", "both", "all", "then", "its", "them",
    "this", "that", "put", "place", "pick", "grab", "take", "move", "set", "drop",
    "open", "close", "shut", "turn", "off", "push", "pull", "press", "toggle",
    "black", "white", "red", "blue", "green", "yellow", "pink", "brown", "gray",
    "grey", "silver", "orange", "purple", "dark", "light", "wooden", "metal",
    "plastic", "ceramic", "glass", "small", "big", "large", "tiny", "tall", "short",
    "flat", "round", "closed",
})


def _upscale_rgb(arr: np.ndarray, min_max_dim: int = 384) -> np.ndarray:
    im_arr = np.asarray(arr, dtype=np.uint8)
    if im_arr.ndim == 2:
        im_arr = np.stack([im_arr] * 3, axis=-1)
    h, w = im_arr.shape[:2]
    max_d = max(h, w)
    if max_d > 0 and max_d < min_max_dim:
        sc = float(min_max_dim) / float(max_d)
        nw = max(1, int(round(w * sc)))
        nh = max(1, int(round(h * sc)))
        return np.asarray(Image.fromarray(im_arr).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    return im_arr


def _encode_image_data_url(rgb: np.ndarray, *, fmt: str = "JPEG", quality: int = 90) -> str:
    arr = np.asarray(rgb, dtype=np.uint8)
    buf = io.BytesIO()
    im = Image.fromarray(arr)
    if fmt.upper() == "PNG":
        im.save(buf, format="PNG")
        mime = "image/png"
    else:
        if im.mode != "RGB":
            im = im.convert("RGB")
        im.save(buf, format="JPEG", quality=int(quality))
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_json_dict(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        return {}
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    start = raw.find("{")
    if start < 0:
        return {}
    dec = json.JSONDecoder()
    try:
        parsed, _ = dec.raw_decode(raw[start:])
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    end = raw.rfind("}")
    if end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


class VlmFusionClient:
    """Multimodal JSON client supporting Steward OpenAI VLM and DeepSeek Anthropic fallback."""

    def __init__(self, config: VlmConfig | None = None):
        self._explicit_config = config

    @property
    def config(self) -> VlmConfig:
        if self._explicit_config is not None:
            return self._explicit_config
        return VlmConfig.from_env()

    def _deepseek_env(self) -> tuple[str, str, str]:
        """Return ``(api_key, base_url, model)`` for DeepSeek Anthropic fallback."""
        if self._explicit_config is not None:
            return "", "", ""
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            return "", "", ""
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/anthropic").strip().rstrip("/")
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
        return key, base_url, model

    @property
    def enabled(self) -> bool:
        if self.config.enabled:
            return True
        return bool(self._deepseek_env()[0])

    def _chat_json_deepseek_anthropic(
        self,
        key: str,
        base_url: str,
        model: str,
        system_prompt: str,
        user_text: str,
        images: Sequence[tuple[str, np.ndarray]],
        *,
        effort_override: str | None = "none",
        timeout_s: float = 45.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        msg_content: list[dict[str, Any]] = []
        for label, img in images:
            if img is None:
                continue
            try:
                buf = io.BytesIO()
                im = Image.fromarray(np.asarray(img, dtype=np.uint8))
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.save(buf, format="JPEG", quality=90)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                msg_content.append({"type": "text", "text": f"[Image: {label}]"})
                msg_content.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                })
            except Exception as exc:
                logger.warning("vlm_fusion: failed to encode image %r: %s", label, exc)
        msg_content.append({"type": "text", "text": str(user_text or "")})

        headers = {
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }
        effort = str(effort_override or os.environ.get("DEEPSEEK_EFFORT", "none")).strip().lower()
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "system": str(system_prompt or ""),
            "messages": [{"role": "user", "content": msg_content}],
        }
        if effort in ("none", "off", "disabled"):
            payload["thinking"] = {"type": "disabled"}
        elif effort in ("low", "medium", "high", "max"):
            payload["output_config"] = {"effort": effort}

        url = base_url if base_url.endswith("/v1/messages") else f"{base_url}/v1/messages"
        eff_timeout = max(5.0, float(timeout_s))

        def _send_once(body: dict[str, Any]) -> dict[str, Any] | None:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            for attempt, delay in enumerate((0.0, 1.5, 4.0)):
                if delay > 0.0:
                    time.sleep(delay)
                try:
                    with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                        return json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    if exc.code in (429, 502, 503, 504) and attempt < 2:
                        continue
                    logger.warning("vlm_fusion: deepseek HTTP %s from %s", exc.code, url)
                    return None
                except Exception as exc:
                    if attempt < 2:
                        continue
                    logger.warning("vlm_fusion: deepseek request failed: %s", type(exc).__name__)
                    return None
            return None

        data = _send_once(payload)
        if not isinstance(data, dict):
            return {}

        def _parse_resp(resp_obj: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
            blocks = resp_obj.get("content") or []
            txt = "\n".join(
                str(b.get("text") or "")
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            )
            return _extract_json_dict(txt), str(resp_obj.get("stop_reason") or ""), txt

        parsed, stop_reason, text = _parse_resp(data)
        if not parsed and effort not in ("none", "off", "disabled"):
            retry_payload = dict(payload)
            retry_payload.pop("output_config", None)
            retry_payload["thinking"] = {"type": "disabled"}
            retry_data = _send_once(retry_payload)
            if isinstance(retry_data, dict):
                parsed, stop_reason, text = _parse_resp(retry_data)
        if not parsed:
            logger.warning(
                "vlm_fusion: deepseek returned empty/non-JSON response (stop_reason=%s, text_len=%d)",
                stop_reason or "unknown",
                len(text),
            )
        return parsed

    def chat_json(
        self,
        system_prompt: str,
        user_text: str,
        images: Sequence[tuple[str, np.ndarray]] = (),
        *,
        effort_override: str | None = "none",
        timeout_s: float | None = None,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Send one multimodal JSON chat completion request.

        Returns ``{}`` gracefully when disabled or on any network/parse error.
        """
        cfg = self.config
        if not cfg.enabled:
            ds_key, ds_url, ds_model = self._deepseek_env()
            if not ds_key:
                return {}
            return self._chat_json_deepseek_anthropic(
                ds_key,
                ds_url,
                ds_model,
                system_prompt,
                user_text,
                images,
                effort_override=effort_override,
                timeout_s=float(timeout_s) if timeout_s is not None else 45.0,
                max_tokens=max_tokens,
            )
        content: list[dict[str, Any]] = []
        for label, img in images:
            if img is None:
                continue
            try:
                content.append({"type": "text", "text": f"[Image: {label}]"})
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": _encode_image_data_url(img, fmt="PNG"),
                        "detail": cfg.image_detail or "high",
                    },
                })
            except Exception as exc:
                logger.warning("vlm_fusion: failed to encode image %r: %s", label, exc)
        content.append({"type": "text", "text": str(user_text or "")})

        messages = [
            {"role": "system", "content": str(system_prompt or "")},
            {"role": "user", "content": content},
        ]
        eff_timeout = float(timeout_s) if timeout_s is not None else max(4.0, float(cfg.timeout_s))
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg.api_key or 'EMPTY'}",
        }
        effort = effort_override if effort_override is not None else cfg.reasoning_effort

        def _post(include_effort: bool) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "model": cfg.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
            }
            if include_effort and effort in ("none", "low", "medium", "high"):
                payload["reasoning_effort"] = effort
            req = urllib.request.Request(
                cfg.completions_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        data: dict[str, Any] | None = None
        try:
            data = _post(include_effort=True)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422) and effort in ("none", "low", "medium", "high"):
                try:
                    data = _post(include_effort=False)
                except Exception as exc2:
                    logger.warning("vlm_fusion: request failed after retry: %s", exc2)
                    return {}
            else:
                logger.warning("vlm_fusion: HTTP %s from %s", exc.code, cfg.completions_url)
                return {}
        except Exception as exc:
            logger.warning("vlm_fusion: request failed: %s", exc)
            return {}

        if not isinstance(data, dict):
            return {}
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return {}
        msg = choices[0].get("message") or {}
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            text = "\n".join(
                str(b.get("text") or "")
                for b in raw_content
                if isinstance(b, dict) and b.get("type") in ("text", None)
            )
        else:
            text = str(raw_content or "")
        return _extract_json_dict(text)


def draw_coord_grid_1000(rgb: np.ndarray, existing_objs: Sequence[dict] = ()) -> np.ndarray:
    """Draw a normalized ``0..1000`` coordinate grid and existing object boxes on ``rgb``."""
    base = _upscale_rgb(rgb, min_max_dim=512)
    h, w = base.shape[:2]
    im = Image.fromarray(base).convert("RGB")
    draw = ImageDraw.Draw(im)

    for v in range(100, 1000, 100):
        x = int(round(w * (v / 1000.0)))
        y = int(round(h * (v / 1000.0)))
        draw.line([(x, 0), (x, h - 1)], fill=(215, 215, 215), width=1)
        draw.line([(0, y), (w - 1, y)], fill=(215, 215, 215), width=1)
        draw.rectangle([x + 1, 1, min(w - 1, x + 28), 13], fill=(20, 20, 20))
        draw.text((x + 3, 2), str(v), fill=(255, 235, 90))
        draw.rectangle([1, y + 1, 28, min(h - 1, y + 13)], fill=(20, 20, 20))
        draw.text((3, y + 2), str(v), fill=(255, 235, 90))

    palette = [
        (40, 240, 90),
        (0, 220, 255),
        (255, 190, 40),
        (255, 90, 210),
        (120, 175, 255),
    ]
    for idx, obj in enumerate(existing_objs):
        if not isinstance(obj, dict):
            continue
        col = palette[idx % len(palette)]
        box = obj.get("box_1000") or obj.get("bbox_1000")
        lbl = str(obj.get("label") or obj.get("category") or obj.get("id") or "")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x0 = int(round(max(0.0, min(1000.0, float(box[0]))) * w / 1000.0))
            y0 = int(round(max(0.0, min(1000.0, float(box[1]))) * h / 1000.0))
            x1 = int(round(max(0.0, min(1000.0, float(box[2]))) * w / 1000.0))
            y1 = int(round(max(0.0, min(1000.0, float(box[3]))) * h / 1000.0))
            if x1 > x0 and y1 > y0:
                draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
                if lbl:
                    draw.rectangle([x0, max(0, y0 - 13), min(w - 1, x0 + 6 * len(lbl) + 6), max(13, y0)], fill=(15, 15, 15))
                    draw.text((x0 + 3, max(1, y0 - 12)), lbl[:18], fill=col)
        else:
            img_xy = obj.get("img_xy")
            if isinstance(img_xy, (list, tuple)) and len(img_xy) == 2:
                px = int(round(max(0.0, min(1.0, float(img_xy[0]))) * w))
                py = int(round(max(0.0, min(1.0, float(img_xy[1]))) * h))
                draw.ellipse([px - 5, py - 5, px + 5, py + 5], outline=col, width=2)
                if lbl:
                    draw.text((min(w - 40, px + 7), max(2, py - 6)), lbl[:18], fill=col)

    return np.asarray(im, dtype=np.uint8)


def _extract_core_tokens(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-z]+", str(text).lower())
        if len(tok) >= 3 and tok not in _TIER2_STOPWORDS
    ]


def _obj_label_corpus(objs: Sequence[Any]) -> str:
    parts: list[str] = []
    for o in objs:
        if isinstance(o, dict):
            for k in ("label", "category"):
                v = o.get(k)
                if v:
                    parts.append(str(v).lower())
            ps = o.get("prompts")
            if isinstance(ps, (list, tuple, set)):
                parts.extend(str(p).lower() for p in ps)
            lbls = o.get("labels")
            if isinstance(lbls, dict):
                parts.extend(str(k).lower() for k in lbls.keys())
        else:
            for attr in ("label", "category"):
                v = getattr(o, attr, None)
                if v:
                    parts.append(str(v).lower())
            ps = getattr(o, "prompts", None)
            if isinstance(ps, (list, tuple, set)):
                parts.extend(str(p).lower() for p in ps)
            lbls = getattr(o, "labels", None)
            if isinstance(lbls, dict):
                parts.extend(str(k).lower() for k in lbls.keys())
    return " ".join(parts)


def needs_tier2_grounding(
    requested_prompts: Sequence[str],
    objects: Sequence[Any],
    img_size: int,
    *,
    task_text: str = "",
) -> bool:
    """Return True if detected labels are sparse or any requested/task noun is missing."""
    distinct_labels: set[str] = set()
    for o in objects:
        if isinstance(o, dict):
            raw_lbl = o.get("label") or o.get("category")
        else:
            raw_lbl = getattr(o, "label", None) or getattr(o, "category", None)
        s = str(raw_lbl or "").strip().lower()
        if s and s not in ("table", "counter", "desk", "floor", "wall", "robot"):
            distinct_labels.add(s)
    min_distinct = 3 if int(img_size) <= 256 else 2
    if len(distinct_labels) < min_distinct:
        return True
    corpus = _obj_label_corpus(objects)
    query_parts = list(requested_prompts or ())
    if task_text:
        query_parts.append(task_text)
    for part in query_parts:
        for tok in _extract_core_tokens(part):
            stem = tok.rstrip("s")
            if tok not in corpus and (len(stem) < 3 or stem not in corpus):
                return True
    return False


def vlm_ground_missing_objects(
    client: VlmFusionClient,
    query_text: str,
    rgb: np.ndarray,
    existing_objs: Sequence[dict] = (),
    *,
    view_label: str = "primary",
    timeout_s: float | None = None,
) -> list[dict[str, Any]]:
    """Ask VLM to locate missed task-relevant objects on a normalized ``0..1000`` grid."""
    if not client.enabled or rgb is None:
        return []
    img_show = _upscale_rgb(rgb, min_max_dim=384)
    coord_grid = draw_coord_grid_1000(rgb, existing_objs)
    sys_p = (
        "You are a precise robotic visual grounding expert. Reply ONLY with strict JSON.\n"
        "You are given two images: a clean RGB view and the same view with a normalized 0..1000 coordinate grid "
        "(x: left=0..right=1000, y: top=0..bottom=1000). Existing colored boxes show already-segmented objects.\n"
        "Locate every task-relevant object, bowl, box, mug, fruit, cup, coaster, drawer handle, stove knob/button, "
        "shelf, or destination needed for the query that is MISSING a box (do NOT duplicate already-boxed objects).\n"
        "Return tight normalized boxes \"box_1000\": [x1, y1, x2, y2] and an interior point \"point_1000\": [u, v] "
        "ON the visible object surface (not empty tabletop).\n"
        "Output STRICT JSON: {\"objects\": [{\"label\": \"...\", \"box_1000\": [x1,y1,x2,y2], \"point_1000\": [u,v]}]}"
    )
    user_t = json.dumps(
        {
            "query": str(query_text or ""),
            "already_detected": [
                {
                    "id": o.get("id"),
                    "label": o.get("label") or o.get("category"),
                    "img_xy": o.get("img_xy"),
                }
                for o in existing_objs
                if isinstance(o, dict)
            ],
        },
        ensure_ascii=False,
    )
    res = client.chat_json(
        sys_p,
        user_t,
        [(view_label, img_show), ("coord_grid_1000", coord_grid)],
        effort_override="none",
        timeout_s=timeout_s,
    )
    out: list[dict[str, Any]] = []
    for it in res.get("objects") or []:
        if not isinstance(it, dict):
            continue
        box = it.get("box_1000")
        pt = it.get("point_1000")
        if box is None and pt is None:
            continue
        lbl = str(it.get("label") or it.get("query") or "object").strip()
        if not lbl:
            continue
        valid_box = None
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                vals = [float(v) for v in box]
                if all(math.isfinite(v) for v in vals) and vals[2] > vals[0] and vals[3] > vals[1]:
                    valid_box = vals
            except (TypeError, ValueError):
                valid_box = None
        valid_pt = None
        if isinstance(pt, (list, tuple)) and len(pt) == 2:
            try:
                vals = [float(v) for v in pt]
                if all(math.isfinite(v) for v in vals):
                    valid_pt = vals
            except (TypeError, ValueError):
                valid_pt = None
        if valid_box is None and valid_pt is None:
            continue
        out.append({"label": lbl, "box_1000": valid_box, "point_1000": valid_pt})
    return out[:6]


def render_grasp_candidates_vis(
    rgb: np.ndarray,
    T_base_cam_cv: np.ndarray,
    fovy: float,
    plans: Sequence[Any],
    embodiment: Any,
    target_pts_base: np.ndarray | None,
    target_label: str,
    arm: str = "active",
    *,
    save_path: Path | None = None,
) -> np.ndarray | None:
    """Render numbered ``[1]..[6]`` 3D gripper U-forks on a zoomed RGB crop for VLM grasp selection."""
    if not plans or rgb is None or T_base_cam_cv is None:
        return None
    try:
        from steward.ego.graspnet_planner import tcp_pose_to_pinch

        arr = np.asarray(rgb, dtype=np.uint8)
        h, w = arr.shape[:2]
        if h < 8 or w < 8:
            return None
        scale = max(1.0, 640.0 / float(max(h, w)))
        uw = max(1, int(round(w * scale)))
        uh = max(1, int(round(h * scale)))
        im = Image.fromarray(arr)
        if scale > 1.0:
            im = im.resize((uw, uh), Image.BILINEAR)
        draw = ImageDraw.Draw(im)

        T_bc = np.asarray(T_base_cam_cv, dtype=np.float64).reshape(4, 4)
        fovy_f = max(5.0, float(fovy or 45.0))
        f_px = (float(h) / 2.0) / math.tan(math.radians(fovy_f) / 2.0)
        cx = (float(w) - 1.0) / 2.0
        cy = (float(h) - 1.0) / 2.0

        def _proj(p_base: np.ndarray) -> tuple[float, float] | None:
            p_cv = (np.asarray(p_base, dtype=np.float64).reshape(3) - T_bc[:3, 3]) @ T_bc[:3, :3]
            if not np.all(np.isfinite(p_cv)) or float(p_cv[2]) <= 0.02:
                return None
            return (
                ((float(p_cv[0]) / float(p_cv[2])) * f_px + cx) * scale,
                ((float(p_cv[1]) / float(p_cv[2])) * f_px + cy) * scale,
            )

        palette = [
            (40, 255, 90),
            (0, 220, 255),
            (255, 220, 40),
            (255, 100, 220),
            (120, 170, 255),
            (255, 140, 40),
        ]
        uv_pts: list[tuple[float, float]] = []
        if target_pts_base is not None and len(target_pts_base) > 0:
            pts_arr = np.asarray(target_pts_base, dtype=np.float64).reshape(-1, 3)
            step = max(1, len(pts_arr) // 120)
            for p in pts_arr[::step]:
                u = _proj(p)
                if u is not None:
                    uv_pts.append(u)

        max_w = float(getattr(embodiment, "max_width_m", 0.08))
        show_plans = list(plans[:6])
        tags: list[str] = []
        for k, gp in enumerate(show_plans, start=1):
            col = palette[(k - 1) % len(palette)]
            Tp = tcp_pose_to_pinch(np.asarray(gp.T_grasp, dtype=np.float64).reshape(4, 4), embodiment)
            pp = Tp[:3, 3]
            R = Tp[:3, :3]
            x_ax, z_ax = R[:, 0], R[:, 2]
            half_w = float(np.clip(0.5 * float(getattr(gp, "width_m", max_w)), 0.008, 0.5 * max_w))
            tip_l = pp + half_w * x_ax
            tip_r = pp - half_w * x_ax
            base_l = tip_l - 0.038 * z_ax
            base_r = tip_r - 0.038 * z_ax
            mid_b = 0.5 * (base_l + base_r)
            wrist = mid_b - 0.044 * z_ax
            for p0, p1 in ((tip_l, base_l), (tip_r, base_r), (base_l, base_r), (mid_b, wrist)):
                a, b = _proj(p0), _proj(p1)
                if a is not None and b is not None:
                    draw.line([a, b], fill=col, width=3)
                    uv_pts.extend((a, b))
            pc = _proj(pp)
            if pc is not None:
                draw.ellipse([pc[0] - 4, pc[1] - 4, pc[0] + 4, pc[1] + 4], fill=col, outline=(10, 10, 10))
            pw = _proj(wrist)
            if pw is not None:
                bx, by = int(pw[0]) - 10, int(pw[1]) - 9
                bx = max(2, min(uw - 26, bx))
                by = max(2, min(uh - 18, by))
                draw.rectangle([bx, by, bx + 22, by + 15], fill=(15, 15, 15), outline=col)
                draw.text((bx + 3, by + 2), f"[{k}]", fill=col)
            src = str((getattr(gp, "meta", None) or {}).get("source", "cgn"))
            tags.append(f"[{k}]:{src[:3]}:{float(getattr(gp, 'score', 0.0)):.2f}")

        if uv_pts:
            us = [u[0] for u in uv_pts]
            vs = [u[1] for u in uv_pts]
            cx_u = 0.5 * (min(us) + max(us))
            cy_u = 0.5 * (min(vs) + max(vs))
            span_u = max(us) - min(us)
            span_v = max(vs) - min(vs)
            half_w = max(140.0, 0.85 * max(span_u, span_v * (uw / max(1.0, uh))))
            half_w = min(half_w, 0.5 * float(uw))
            half_h = min(0.5 * float(uh), half_w * (uh / max(1.0, uw)))
            x0 = int(max(0, min(uw - 2 * half_w, cx_u - half_w)))
            y0 = int(max(0, min(uh - 2 * half_h, cy_u - half_h)))
            x1 = int(min(uw, x0 + 2 * half_w))
            y1 = int(min(uh, y0 + 2 * half_h))
            if (x1 - x0) >= 64 and (y1 - y0) >= 48:
                im = im.crop((x0, y0, x1, y1)).resize((uw, uh), Image.BILINEAR)

        bar_h = 24
        out_im = Image.new("RGB", (uw, uh + bar_h), (18, 18, 22))
        out_im.paste(im, (0, bar_h))
        od = ImageDraw.Draw(out_im)
        od.text((6, 5), f"{arm} {target_label or 'object'} | " + " ".join(tags), fill=(245, 245, 245))
        if save_path is not None:
            sp = Path(save_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            out_im.save(sp)
        return np.asarray(out_im, dtype=np.uint8)
    except Exception as exc:
        logger.warning("vlm_fusion: render_grasp_candidates_vis failed: %s", exc)
        return None


def vlm_select_grasp_pose(
    client: VlmFusionClient,
    cand_rgb: np.ndarray,
    task_instruction: str,
    target_label: str,
    arm: str,
    num_candidates: int,
    *,
    timeout_s: float | None = None,
) -> int | None:
    """Ask VLM to pick the best numbered 3D gripper fork ``[1..K]`` on a zoomed crop."""
    if not client.enabled or cand_rgb is None or int(num_candidates) < 2:
        return None
    sys_p = (
        "You choose the best robot parallel-jaw grasp pose from numbered 3D U-fork overlays drawn on a zoomed RGB view.\n"
        "Each numbered fork [1]..[K] shows the two finger pads (parallel tines) and wrist stem of one collision-free, IK-reachable candidate grasp.\n"
        "Pick the single fork whose finger pads cleanly straddle the intended solid target part without crushing adjacent lids/obstacles "
        "and with an approach direction well suited for the task (e.g., gripping a pot handle cleanly from outside, a bottle body firmly, or a cup rim securely).\n"
        "Output STRICT JSON only: {\"choice\": <integer 1..K>, \"reason\": \"short phrase\"}"
    )
    user_p = (
        f"Task: {task_instruction or 'pick up the target object'}\n"
        f"Target: {target_label or 'object'} | Arm: {arm or 'active'} | Candidates: 1..{int(num_candidates)}\n"
        "Which numbered grasp fork is best?"
    )
    res = client.chat_json(
        sys_p,
        user_p,
        [("grasp_candidates_zoom", np.asarray(cand_rgb, dtype=np.uint8))],
        effort_override="none",
        timeout_s=timeout_s,
    )
    raw = res.get("choice")
    try:
        choice = int(raw)
    except (TypeError, ValueError):
        return None
    if not (1 <= choice <= int(num_candidates)):
        return None
    return choice


def vlm_verify_holding(
    client: VlmFusionClient,
    wrist_rgb: np.ndarray,
    pri_rgb: np.ndarray | None,
    label: str,
    *,
    timeout_s: float | None = None,
) -> bool | None:
    """Ask VLM whether an object is physically held between the gripper pads."""
    if not client.enabled or wrist_rgb is None:
        return None
    sys_p = (
        "You verify whether a parallel-jaw robot gripper is currently HOLDING ANY physical object in mid-air.\n"
        "Look closely at the eye-in-hand camera image (the two gripper finger pads sit at the very BOTTOM edge). "
        "Judge PURELY by physical grasp geometry: when an object IS held, part of it (a rim, edge, block, box, bottle, "
        "lid, or handle) physically touches or is pinched between the finger pads at the bottom edge AND rises with the gripper.\n"
        "Do NOT reject because the object's color, material, or wording differs from the hint label.\n"
        "An object merely sitting far below on the table with empty air/table visible directly between the finger pads "
        "is NOT held. Use the external view as a cross-check.\n"
        "Output STRICT JSON only: {\"holding\": true/false, \"reason\": \"short phrase\"}"
    )
    imgs: list[tuple[str, np.ndarray]] = [("eye_in_hand_closeup", _upscale_rgb(wrist_rgb))]
    if pri_rgb is not None:
        imgs.append(("primary_view", _upscale_rgb(pri_rgb)))
    res = client.chat_json(
        sys_p,
        f"Approximate target hint (do NOT reject over color/name mismatch): {label or 'object'}. "
        "Is ANY physical object currently pinched and lifted by the gripper?",
        imgs,
        effort_override="none",
        timeout_s=timeout_s,
    )
    if "holding" not in res:
        return None
    val = res.get("holding")
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0"):
            return False
    return None


def vlm_verify_pour(
    client: VlmFusionClient,
    before_wrist: np.ndarray | None,
    after_wrist: np.ndarray | None,
    before_pri: np.ndarray | None,
    after_pri: np.ndarray | None,
    held_label: str = "container",
    dest_label: str = "target container",
    *,
    timeout_s: float | None = None,
) -> dict[str, str] | None:
    """Compare BEFORE vs AFTER pour images via VLM to verify whether contents poured."""
    if not client.enabled:
        return None
    imgs: list[tuple[str, np.ndarray]] = []
    for name, im in (
        ("wrist_BEFORE_pour", before_wrist),
        ("wrist_AFTER_pour", after_wrist),
        ("primary_BEFORE_pour", before_pri),
        ("primary_AFTER_pour", after_pri),
    ):
        if im is not None:
            imgs.append((name, _upscale_rgb(im)))
    if len(imgs) < 2:
        return None
    sys_p = (
        "You verify whether a robot successfully POURED contents from a held source container into a target container.\n"
        "Compare the BEFORE_pour and AFTER_pour images carefully (both wrist close-up and primary view when provided).\n"
        "Classify the outcome strictly as one of:\n"
        "- \"poured\": the source container is clearly emptied or noticeably has fewer contents than BEFORE, and items did NOT spill outside onto the counter/floor.\n"
        "- \"still_inside\": the contents clearly remain inside the held source container (pour angle or shake was insufficient).\n"
        "- \"spilled_outside\": contents visibly fell outside the target container onto the counter or floor.\n"
        "Output STRICT JSON only: {\"status\": \"poured\"|\"still_inside\"|\"spilled_outside\", \"reason\": \"short phrase\"}"
    )
    user_p = (
        f"Source container held by gripper: {held_label or 'container'}.\n"
        f"Target destination container: {dest_label or 'target container'}.\n"
        "Compare BEFORE_pour vs AFTER_pour. Did the contents pour into the target container, stay inside, or spill outside?"
    )
    res = client.chat_json(sys_p, user_p, imgs, effort_override="none", timeout_s=timeout_s)
    raw_st = str(res.get("status") or "").strip().lower()
    if raw_st not in ("poured", "still_inside", "spilled_outside"):
        return None
    return {"status": raw_st, "reason": str(res.get("reason") or "")[:120]}
