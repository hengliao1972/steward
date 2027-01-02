"""Check the SAPIEN per-view quality gates without SAPIEN or an NPU."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def metrics():
    path = Path(__file__).resolve().parents[1] / "benchmarks/sapien_quality.py"
    spec = importlib.util.spec_from_file_location("metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_instance_catches_local_error_and_no_background_bleed(metrics):
    rgb = np.zeros((160, 160, 3), np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[10:24, 10:24] = True
    out = rgb.copy()
    out[mask, 1] = 255
    row = metrics.score_view(rgb, out, mask, depth=mask, rendered_depth=mask * 1.001, rendered_target=mask)
    assert row["ssim"] > .95 and row["target_ssim"] < .7
    assert row["target_mae"] == 85 and row["target_windows"] == 64
    assert row["target_depth_mm"] == pytest.approx(1) and row["target_iou"] == 1
    blank = metrics.score_view(rgb, rgb, ~np.ones_like(mask))
    assert blank["target_ssim"] is None
    result = metrics.summarize([blank, row])
    assert result["ssim"]["below_095"] == 0
    assert result["target_ssim"]["missing"] == result["target_ssim"]["below_095"] == 1
    assert result["target_ssim"]["minimum"] == row["target_ssim"]


def test_exact_threshold_and_bad_input(metrics):
    assert metrics.summarize([dict(ssim=.95, target_ssim=.95)])["ssim"]["below_095"] == 0
    with pytest.raises(ValueError):
        metrics.summarize([])
    with pytest.raises(ValueError):
        metrics.score_view(np.zeros(3), np.zeros(3), np.zeros(1))
