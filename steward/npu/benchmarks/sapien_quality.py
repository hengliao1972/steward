"""Score one paired SAPIEN view against native RGB, metric depth and a native instance mask."""
from __future__ import annotations

import numpy as np


def _sum7(x):
    # Valid windows only. No reflected border or pixels from outside a target.
    for axis in (0, 1):
        partial = x.cumsum(axis=axis, dtype=np.float64)
        if axis == 0:
            x = partial[6:].copy()
            x[1:] -= partial[:-7]
        else:
            x = partial[:, 6:].copy()
            x[:, 1:] -= partial[:, :-7]
    return x


def _mean(values):
    return float(np.mean(values)) if values.size else None


def score_view(reference, rendered, target, *, depth=None, rendered_depth=None, rendered_target=None):
    """Use RGB uint8 and depth in metres. A missing or tiny target is unscored."""
    a, b = np.asarray(reference), np.asarray(rendered)
    target = np.asarray(target, bool)
    if (a.ndim != 3 or a.shape[2] != 3 or a.shape != b.shape or min(a.shape[:2]) < 7
            or a.dtype != np.uint8 or b.dtype != np.uint8 or target.shape != a.shape[:2]):
        raise ValueError("Expected equal H x W x 3 uint8 RGB and H x W labels, at least 7 x 7")
    a, b = a.astype(float), b.astype(float)
    u, v = _sum7(a) / 49, _sum7(b) / 49
    contrast = (2 * (_sum7(a*b) - 49*u*v) / 48 + 58.5225)
    dispersion = (_sum7(a*a + b*b) - 49*(u*u + v*v)) / 48 + 58.5225
    ssim = ((2*u*v + 6.5025) * contrast / ((u*u + v*v + 6.5025) * dispersion)).mean(axis=2)
    good = _sum7(target) == 49
    mae = np.abs(a - b).mean(axis=2)
    result = dict(ssim=_mean(ssim), mae=_mean(mae), target_pixels=int(target.sum()),
                  target_windows=int(good.sum()), target_mae=_mean(mae[target]),
                  target_ssim=_mean(ssim[good]) if good.sum() >= 50 else None)
    if rendered_target is not None:
        candidate = np.asarray(rendered_target, bool)
        if candidate.shape != target.shape:
            raise ValueError("Target masks differ in shape")
        result["target_iou"] = _mean((target & candidate)[target | candidate])
    if depth is not None or rendered_depth is not None:
        z, w = np.asarray(depth, float), np.asarray(rendered_depth, float)
        if (z.shape != target.shape or w.shape != z.shape or not np.isfinite(z).all()
                or not np.isfinite(w).all()):
            raise ValueError("Expected two finite, equally sized H x W depth maps")
        valid = (z > 0) & (w > 0)
        error = np.abs(z - w) * 1000
        result.update(depth_mm=_mean(error[valid]), target_depth_mm=_mean(error[valid & target]),
                      depth_iou=_mean(valid[(z > 0) | (w > 0)]))
    return result


def summarize(rows):
    """Keep coverage gaps distinct from threshold failures. Call separately per instance/layer."""
    rows = list(rows)
    if not rows:
        raise ValueError("No paired views")
    result = {"views": len(rows)}
    for key in ("ssim", "target_ssim"):
        values = np.asarray([r[key] for r in rows if r[key] is not None], float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite metric")
        result[key] = dict(mean=_mean(values), minimum=float(values.min()) if values.size else None,
                           below_095=int((values < .95).sum()), missing=len(rows) - len(values))
    return result
