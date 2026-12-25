"""Unit tests for LIBERO-Plus fog resolution patch and Route-A PRO/Plus evaluator helpers."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PORTS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports"
if str(PORTS_DIR) not in sys.path:
    sys.path.insert(0, str(PORTS_DIR))

from eval_libero_route_a import (  # noqa: E402
    _extract_pro_base_suite,
    _load_steward_test_specs,
    _parse_indices,
    _resolve_benchmark_env,
)
from libero_plus_port import _patch_fog_for_resolution  # noqa: E402


def _fake_plasma_fractal(mapsize: int = 256, wibbledecay: float = 3) -> np.ndarray:
    return np.full((mapsize, mapsize), 0.25, dtype=np.float32)


def test_patch_fog_scales_mapsize_for_360_and_512():
    called = {"orig": 0}

    def orig_fog(x, severity=1):
        called["orig"] += 1
        arr = np.asarray(x, dtype=np.float32)
        if max(arr.shape[:2]) > 256:
            raise ValueError("broadcast mismatch on >256")
        return arr

    ew = SimpleNamespace(fog=orig_fog, plasma_fractal=_fake_plasma_fractal)
    _patch_fog_for_resolution(ew)
    # Idempotent
    patched_fn = ew.fog
    _patch_fog_for_resolution(ew)
    assert ew.fog is patched_fn

    for sz in (360, 512):
        img = np.full((sz, sz, 3), 120, dtype=np.uint8)
        out = ew.fog(img, severity=5)
        assert out.shape == (sz, sz, 3)
        assert float(out.min()) >= 0.0 and float(out.max()) <= 255.0

    # Small resolution delegates to orig_fog
    small = np.full((128, 128, 3), 100, dtype=np.uint8)
    out_small = ew.fog(small, severity=1)
    assert out_small.shape == (128, 128, 3)
    assert called["orig"] == 1


def test_load_steward_test_specs_pro_and_plus():
    pro = _load_steward_test_specs("libero_pro")
    assert len(pro) == 150
    assert {r["perturbation"] for r in pro} == {"lan", "object", "swap", "task"}
    assert _extract_pro_base_suite("libero_object_object", "object") == "libero_object"
    assert _extract_pro_base_suite("libero_10_task", "task") == "libero_10"
    obj_obj = [r for r in pro if r["suite"] == "libero_object_object"]
    assert len(obj_obj) == 10
    assert all(r["base_suite"] == "libero_object" for r in obj_obj)

    plus = _load_steward_test_specs("libero_plus")
    assert len(plus) == 200
    assert len({r["perturbation"] for r in plus}) == 7
    assert len({(r["suite"], r["task_id"], r["init"]) for r in plus}) == 200


def test_parse_indices():
    assert _parse_indices("all", 5) == [0, 1, 2, 3, 4]
    assert _parse_indices("0,2-3,2", 5) == [0, 2, 3]
    assert _parse_indices("8,43,46,149", 200) == [8, 43, 46, 149]


def test_resolve_benchmark_env():
    s_l, r_l, c_l, e_l = _resolve_benchmark_env("libero")
    s_p, r_p, c_p, e_p = _resolve_benchmark_env("libero_pro")
    s_pl, r_pl, c_pl, e_pl = _resolve_benchmark_env("libero_plus")

    assert s_l == "libero_port.py"
    assert s_p == "libero_pro_port.py"
    assert s_pl == "libero_plus_port.py"
    assert len({r_l, r_p, r_pl}) == 3
    assert len({c_l, c_p, c_pl}) == 3
    assert e_l == {} and e_p == {}
    if Path("/mnt/sfs_turbo/guzhai/code/gy_rua/.magick_env").exists():
        assert e_pl.get("MAGICK_HOME") == "/mnt/sfs_turbo/guzhai/code/gy_rua/.magick_env"
    assert os.path.basename(r_pl) == "LIBERO-plus"
