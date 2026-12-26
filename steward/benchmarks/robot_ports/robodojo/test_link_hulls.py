"""Offline checks for the X5 collision model and the dynamics library ABI."""
import ctypes
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pxr")
from scipy.spatial import ConvexHull

from npu_dynamics import NpuWorld, link_hull


def unpack(vertices):
    record = np.asarray(link_hull({"hull": vertices}), dtype=np.float32)
    assert record.shape == (120,)
    assert np.isfinite(record).all()
    selected = record[4:76].reshape(24, 3)
    assert np.all(np.linalg.norm(selected-record[:3], axis=1) <= record[3]+1e-6)
    ids = record[76:].astype(int)
    np.testing.assert_array_equal(record[76:], ids)
    faces = np.stack((ids % 24, ids//24 % 24, ids//576), axis=1)
    assert faces.min() == 0 and faces.max() == 23
    triangles = selected[faces]
    area = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    assert np.all(np.linalg.norm(area, axis=1) > 0)
    return selected


def test_packed_hull_retains_vertices_and_face_indices():
    raw = np.random.default_rng(72).normal(size=(100, 3))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    vertices = unpack(raw)
    assert len(np.unique(vertices, axis=0)) == 24
    assert all(np.any(np.all(raw.astype(np.float32) == v, axis=1)) for v in vertices)


def test_insufficient_vertices_cannot_silently_fill_a_model():
    cube = np.indices((2, 2, 2)).reshape(3, -1).T
    with pytest.raises(ValueError, match="topology"):
        link_hull({"hull": cube})


def test_old_library_is_rejected_before_the_first_launch(monkeypatch, tmp_path):
    old = tmp_path/"old.so"
    old.write_bytes(b"old")
    monkeypatch.setenv("STEWARD_NPU_DYNAMICS", str(old))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(ctypes, "CDLL", lambda path: SimpleNamespace(advance_x5_v2=object(), advance_x5_v3=object()))
    with pytest.raises(RuntimeError, match="Rebuild"):
        NpuWorld()


@pytest.mark.skipif(not os.getenv("ROBODOJO_ASSETS"), reason="requires the X5 USD")
def test_x5_reduced_faces_bound_vertex_error():
    from physx_stack import robot, stage_for

    links, _ = robot(stage_for(Path(os.environ["ROBODOJO_ASSETS"])/"Robots/x5/ARX.usd"))
    assert len(links) == 9
    for link in links:
        points = link["hull"]
        planes = ConvexHull(unpack(points)).equations
        # Maximum signed distance from any source vertex to any selected face plane.
        assert (points @ planes[:, :3].T + planes[:, 3]).max() < .004
