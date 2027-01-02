"""Host-only regression cases for triangle orientation and shared map aliases."""
import importlib.util
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from steward_npu.sim_bridge.normal_frame import glb_orientation, orientation, oriented_image


def test_mirror_and_degenerate_uv():
    xyz = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), (5, 1, 1))
    uv = xyz[..., :2].copy()
    uv[1, :, 0] *= -1
    uv[2, :, 1] *= -1
    uv[3] *= -1
    uv[4] = 0
    tangent = np.broadcast_to([1., 0, 0], xyz.shape)
    bitangent = np.broadcast_to([0., 1, 0], xyz.shape)
    assert orientation(xyz, uv, tangent, bitangent).tolist() == [0, 1, 2, 3, 0]
    assert orientation(xyz, uv, tangent, -bitangent).tolist() == [2, 3, 0, 1, 0]


def test_authored_sign_and_interleaved_glb(tmp_path):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    f = np.array([[0, 1, 2]])
    normals = np.tile([0, 0, 1], (3, 1))
    t = np.tile([1, 0, 0, -1], (3, 1))
    data = np.column_stack((v, v[:, :2], normals, t)).astype("<f4").tobytes()
    attrs = dict(POSITION=0, TEXCOORD_0=1, NORMAL=2, TANGENT=3)
    doc = dict(buffers=[dict(byteLength=len(data))],
               bufferViews=[dict(buffer=0, byteLength=len(data), byteStride=48)],
               accessors=[dict(bufferView=0, byteOffset=offset, count=3, componentType=5126, type=typ)
                          for offset, typ in zip([0, 12, 20, 32], ["VEC3", "VEC2", "VEC3", "VEC4"])],
               materials=[dict(normalTexture=dict(index=0))],
               meshes=[dict(primitives=[dict(attributes=attrs, material=0)])])
    path = tmp_path / "mesh.glb"

    def write():
        js = json.dumps(doc).encode()
        js += b" " * (-len(js) % 4)
        path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(js) + len(data), len(js), b"JSON")
                         + js + struct.pack("<I4s", len(data), b"BIN\0") + data)

    write()
    assert glb_orientation(path, v, f, v[:, :2], normals).tolist() == [2]
    assert glb_orientation(path, v, f[:, ::-1], v[:, :2], normals) is None
    assert glb_orientation(path, v, f, v[:, :2] + .1, normals) is None
    del attrs["TANGENT"]
    write()
    assert glb_orientation(path, v, f, v[:, :2], normals) is None
    path.write_bytes(b"glTF")
    assert glb_orientation(path, v, f, v[:, :2], normals) is None


def test_shared_sapien2_linear_map(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "benchmarks/simplerenv/npu_renderer/_fused.py"
    spec = importlib.util.spec_from_file_location("convert_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = np.array([[[1, 3, 5], [20, 60, 90]]], np.uint8)
    Image.fromarray(raw).save(tmp_path / "a.png")
    mat = dict(base_color=[1] * 4, metallic=.3, roughness=.1, specular=.4,
               normal_tex=dict(file="a.png"), rough_tex=dict(file="a.png"))
    (tmp_path / "materials.json").write_text(json.dumps(dict(materials=[mat])))
    (tmp_path / "lights.json").write_text('{"lights": []}')
    np.savez(tmp_path / "geo.npz", V=np.eye(3), F=np.tile([0, 1, 2], (5, 1)))
    np.savez(tmp_path / "texpack.npz", uv=np.eye(3)[:, :2], vn=np.eye(3), tri_flat=np.zeros(5),
             tri_mat=np.zeros(5, dtype=int), normal_frame=np.array([0, 1, 2, 3, 2], np.uint8))
    out = module.convert(tmp_path / "geo.npz", tmp_path)
    with np.load(out / "lit_extra.npz") as lit, np.load(out / "template.npz") as pack:
        assert lit["tn"].tolist() == [0, 1, 2, 3, 2]
        assert lit["tr"].tolist() == [0] * 5
        np.testing.assert_array_equal(raw, pack["tex_0"])
        np.testing.assert_array_equal(pack["tex_2"][0, 0], [1, 252, 5])
        for i in range(4):
            np.testing.assert_array_equal(oriented_image(pack[f"tex_{i}"], i), raw)

    mat["normal_tex"]["filter_mode"] = "nearest"
    other = dict(mat, normal_tex=dict(file="a.png", filter_mode="linear"))
    (tmp_path / "materials.json").write_text(json.dumps(dict(materials=[mat, other])))
    np.savez(tmp_path / "texpack.npz", uv=np.eye(3)[:, :2], vn=np.eye(3), tri_flat=np.zeros(5),
             tri_mat=np.array([0, 1, 0, 1, 1]), normal_frame=np.array([0, 1, 2, 3, 2], np.uint8))
    monkeypatch.setenv("SX_NPU_S2_NORMALS", "1")
    vendor = tmp_path / "custom_op/vendors/customize"
    vendor.mkdir(parents=True)
    monkeypatch.setenv("STEWARD_NPU_TEX_VENDOR", str(vendor))
    with np.testing.assert_raises(ValueError):
        module.convert(tmp_path / "geo.npz", tmp_path)
    (tmp_path / "build_record.json").write_text(json.dumps(dict(sapien2_normal_sha256="a" * 64)))
    module.convert(tmp_path / "geo.npz", tmp_path)
    with np.load(out / "lit_extra.npz") as lit:
        linear = 1 << 29
        flag = linear | (1 << 30)
        assert lit["tn"].tolist() == [flag, linear | 1, flag | 2, linear | 3, linear | 2]
        assert lit["tr"].tolist() == [0] * 5


def test_sapien2_normal_kernel_build_copy(tmp_path):
    import shutil

    path = (Path(__file__).resolve().parents[1] / "ascendsim/common/npu_ascriptor_t2"
            / "src_tree/src/proxy2real_render/custom_op")
    spec = importlib.util.spec_from_file_location("nearest_build", path / "sapien2_normals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "op_kernel").mkdir()
    header = Path("op_kernel/sapien_batch_pbr_shade_vec.h")
    shutil.copyfile(path / "project" / header, tmp_path / header)
    signature = module.configure_sapien2_normals(tmp_path)
    assert len(signature) == 64
    assert "nearest_mask" in (tmp_path / header).read_text()
    assert "surface_bits" in (tmp_path / header).read_text()
    with np.testing.assert_raises(ValueError):
        module.configure_sapien2_normals(tmp_path)
