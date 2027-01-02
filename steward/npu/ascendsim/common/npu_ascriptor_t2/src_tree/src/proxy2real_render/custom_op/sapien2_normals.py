"""Build a derived kernel with SAPIEN 2 normal orientation and filtering."""

import hashlib


_BASE = "63244767fd6f3529e0bd850a6c8465034df58702a54b4ea8f708004059d31bf1"
# A tagged normal ID is out of bounds on an old kernel. The converter checks the
# selected build record before setting this bit, and the base project stays intact.
_DECODE = """int32_t tid = ub_tex_id.load(i);
            if (tex_id_ub_addr == OFF_TN && tid >= 0 && (tid & 0x20000000)) {
                if (tid & 0x40000000) nearest_mask |= 1ULL << i;
                tid &= 0x1fffffff;
            }"""
_WEIGHTS = """// The current grid is uv * size - 0.5. Selecting the upper neighbour
    // at fraction >= 0.5 gives floor(uv * size), including wrap at zero.
    if (nearest_mask) {
        const auto ax = ub_f(OFF_AX_F);
        const auto ay = ub_f(OFF_AY_F);
        for (int32_t i = 0; i < 64; ++i) {
            if ((nearest_mask >> i) & 1ULL) {
                ax.store(i, ax.load(i) >= 0.5f ? 1.0f : 0.0f);
                ay.store(i, ay.load(i) >= 0.5f ? 1.0f : 0.0f);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    """


def configure_sapien2_normals(project):
    path = project / "op_kernel/sapien_batch_pbr_shade_vec.h"
    if hashlib.sha256(path.read_bytes()).hexdigest() != _BASE:
        raise ValueError("Unexpected source for SapienBatchPbrShade")
    source = path.read_text()
    for old, new in (
        ("const auto ub_tex_id = ub_i(tex_id_ub_addr);",
         "uint64_t nearest_mask = 0ULL;\n    const auto ub_tex_id = ub_i(tex_id_ub_addr);"),
        ("int32_t tid = ub_tex_id.load(i);", _DECODE),
        ("// Read integer texel coordinates", _WEIGHTS + "// Read integer texel coordinates"),
        ("const int32_t tt = tn_ub.load(i);",
         "const int32_t raw_tn = tn_ub.load(i);\n"
         "                        const bool s2 = raw_tn >= 0 && (raw_tn & 0x20000000);\n"
         "                        if (s2) surface_bits |= 1ULL << i;\n"
         "                        const int32_t tt = s2 ? (raw_tn & 0x1fffffff) : raw_tn;"),
        ("// Normal map (mip 0, RGB + TBN apply)",
         "uint64_t surface_bits = 0ULL;\n            // Normal map (mip 0, RGB + TBN apply)"),
        ("const uint64_t goodn_bits = tn_bits & ub_m(MSK_GOODN).load(0);",
         "const uint64_t goodn_bits = tn_bits & ub_m(MSK_GOODN).load(0);\n"
         "                surface_bits &= goodn_bits;"),
        ("v_muls_64(s1, nwx, -1.0f);",
         "// SAPIEN 2 maps perturb a visible surface. A tangent-space normal\n"
         "                // crossing the horizon does not turn that surface into a back face.\n"
         "                if (surface_bits) {\n"
         "                    PipeBarrier<PIPE_ALL>();\n"
         "                    set_mask_u64(MSK_TMP0, ub_m(MSK_TMP0).load(0) & ~surface_bits);\n"
         "                    PipeBarrier<PIPE_ALL>();\n"
         "                }\n"
         "                v_muls_64(s1, nwx, -1.0f);"),
    ):
        if source.count(old) != 1:
            raise ValueError(f"Unexpected sampler layout: {old}")
        source = source.replace(old, new)
    path.write_bytes(source.encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()
