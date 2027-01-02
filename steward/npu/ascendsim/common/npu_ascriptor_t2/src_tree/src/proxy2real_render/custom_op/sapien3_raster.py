"""SAPIEN 3 raster output and level-zero texture specialization for a private CANN snapshot."""

import hashlib


_LEVEL_ZERO = """            if (any_tb && max_levels == 1 && !modulate) {
                PipeBarrier<PIPE_ALL>();
                uint64_t mask = 0ULL;
                const auto ids = ub_i(OFF_TB);
                for (int32_t i = 0; i < valid; ++i) {
                    if ((hit_bits >> i) & 1ULL) {
                        const int32_t t = ids.load(i);
                        if (t >= 0 && t < ntex) mask |= (1ULL << i);
                        else if (t >= ntex) sample_err = 1;
                    }
                }
                if (mask != 0ULL) {
                    const uint64_t r = OFF_OUT_RGB, g = r + VEC_B, b = g + VEC_B;
                    sample_bilinear_64(mask, OFF_TB, OFF_L0_I, true, true, ntex, max_levels, atlas_texels,
                                       buf4, mip_meta, cached_mip_idx, sample_err, r, g, b);
                    set_mask_u64(MSK_TB, mask);
                    PipeBarrier<PIPE_ALL>();
                    v_sel_64(OFF_ALB, MSK_TB, r, OFF_ALB);
                    v_sel_64(OFF_ALB + VEC_B, MSK_TB, g, OFF_ALB + VEC_B);
                    v_sel_64(OFF_ALB + 2 * VEC_B, MSK_TB, b, OFF_ALB + 2 * VEC_B);
                    PipeBarrier<PIPE_V>();
                }
            } else if (any_tb) {"""


_DECODE = """                int32_t tn = tmeta_u.load(u * 8 + 7);
                // Extended normal slots start at ntex. The quotient counts
                // backwards from the end of V4 in six-vector frame records.
                if (ntex > 0 && tn >= ntex) {
                    const int32_t frame = tn / ntex;
                    if (frame > vertex_count / 6) {
                        shade_err = 1;
                        tn = -1;
                    } else {
                        frames[u] = vertex_count - frame * 6;
                        frame_bits |= (1ULL << u);
                        tn %= ntex;
                    }
                    tmeta_u.store(u * 8 + 7, tn);
                }"""

_INTERPOLATE = """                if (frame_bits != 0ULL) {
                    // The position records are dead here. Reuse their 96 bytes
                    // for T0, B0, T1, B1, T2, B2. Preserve ordinary lanes.
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t u = 0; u < U; ++u) {
                        if ((frame_bits >> u) & 1ULL) {
                            gm_to_ub_pad(vtri_u[u * 24], v4[(int64_t)frames[u] * 4LL], 1, 96, 0, 0);
                        }
                    }
                    uint64_t lanes = 0ULL;
                    for (int32_t i = 0; i < valid; ++i) {
                        if ((frame_bits >> lane_u[i]) & 1ULL) lanes |= (1ULL << i);
                    }
                    set_mask_u64(MSK_TMP0, lanes & hit_bits);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t row = 0; row < 3; ++row) {
                        const uint64_t r = ent_base_addr + (12 + row * 3) * 4;
                        v_gather_64(ur0, OFF_U_SEQ_ENT, r);
                        v_gather_64(ur1, OFF_U_SEQ_ENT, r + 4);
                        v_gather_64(ur2, OFF_U_SEQ_ENT, r + 8);
                        for (int32_t axis = 0; axis < 2; ++axis) {
                            for (int32_t corner = 0; corner < 3; ++corner) {
                                const uint64_t a = OFF_VTRI_U + corner * 32 + axis * 16;
                                v_gather_64(uv0x, OFF_U_SEQ96, a);
                                v_gather_64(uv0y, OFF_U_SEQ96, a + 4);
                                v_gather_64(uv0z, OFF_U_SEQ96, a + 8);
                                PipeBarrier<PIPE_V>();
                                v_dot3_64(uv1x, uv0x, uv0y, uv0z, ur0, ur1, ur2);
                                PipeBarrier<PIPE_V>();
                                v_gather_64(uv1y, OFF_U_OFF4, uv1x);
                                PipeBarrier<PIPE_V>();
                                if (corner == 0) v_mul_64(uv1z, c0, uv1y);
                                else v_mla_64(uv1z, corner == 1 ? c1 : c2, uv1y);
                                PipeBarrier<PIPE_V>();
                            }
                            const uint64_t dst = axis == 0
                                ? (row == 0 ? p_tw_x : (row == 1 ? p_tw_y : p_tw_z))
                                : (row == 0 ? p_bw_x : (row == 1 ? p_bw_y : p_bw_z));
                            v_sel_64(dst, MSK_TMP0, uv1z, dst);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }"""


def _install_frames(source):
    entries = (
        ("            bool any_tb = false,", "            int32_t frames[64];\n"
         "            uint64_t frame_bits = 0ULL;\n            bool any_tb = false,"),
        ("                const int32_t tn = tmeta_u.load(u * 8 + 7);", _DECODE),
        ("                // good_n = ", _INTERPOLATE + "\n\n                // good_n = "),
    )
    for old, new in entries:
        if source.count(old) != 1:
            raise ValueError("Unexpected SAPIEN corner frame layout")
        source = source.replace(old, new)
    return source


def configure_raster(project):
    """Skip LOD gradients only for a one-level atlas. Match native Color.astype(uint8)."""
    header = project / "op_kernel/sapien_batch_pbr_shade_vec.h"
    source = header.read_text()
    sampling = "            if (any_tb) {\n                // Compute analytic UV derivatives dux, duy"
    rounding = "            vadds(ub_f(factors_addr).ptr(), ub_f(factors_addr).ptr(), 0.5f, (uint8_t)3, 1, 1, 8, 8);"
    if source.count(sampling) != 1 or source.count(rounding) != 1:
        raise ValueError("Unexpected SAPIEN raster shader")
    source = source.replace(sampling, _LEVEL_ZERO + "\n                // Compute analytic UV derivatives dux, duy")
    source = source.replace(rounding, "            // SAPIEN truncates the scaled color before RGB8 output.")
    source = _install_frames(source)
    header.write_bytes(source.encode())
    return hashlib.sha256(header.read_bytes()).hexdigest()


def _wide_products(source):
    '''Reuse each compensated product instruction across all three packed XYZ blocks.'''
    for first in (20, 77):
        def declaration(index):
            return f"        const Tensor<float, Position::UB> view_{index} ="

        start = source.index(declaration(first))
        end = source.index(declaration(first + 36), start)
        block = source[start:source.index(declaration(first + 12), start)]
        if (source[start:end].count("(float)(4097.0f)") != 6
                or block.count("SetVectorMask(384)") != 17 or block.count("(uint8_t)(6)") != 17):
            raise ValueError("Unexpected SAPIEN product layout")
        # Products and errors already occupy three adjacent 384-word vectors each.
        # Widen the eight temporaries into unused UB bytes [131072, 167936).
        for i in range(8):
            token = f"= work[{4224 + i * 384}];"
            if block.count(token) != 1:
                raise ValueError("Unexpected SAPIEN transform scratch layout")
            block = block.replace(token, f"((uint64_t){131072 + i * 4608});")
        block = block.replace("SetVectorMask(384)", "SetVectorMask(1152)").replace("(uint8_t)(6)", "(uint8_t)(18)")
        source = source[:start] + block + source[end:]
    return source


def configure_transform(project):
    '''Reuse the vectorized pose offsets from the paired RoboTwin kernel on complete tiles.'''
    kernel = project / "op_kernel"
    header = kernel / "robocasa_batch_transform_vertices_vec.h"
    source = header.read_text()
    donor = (kernel / "robo_twin_batch_transform_vertices_vec.h").read_text()

    def section(start, stop):
        begin = donor.index(start)
        return donor[begin:donor.index(stop, begin)]

    layout = section("    const Tensor<uint32_t, Position::UB> entity_offsets(", "    const int32_t mul_8 =")
    offsets = section("            ResetMask();  // #93", "        } else {")
    tile = "    const int32_t mul_3 = idiv_1 * 128;"
    cached = "        if (pose_count <= 512) {  // #77 #140"
    if (source.count(tile) != 1 or source.count(cached) != 1 or "entity_offsets" in source
            or "vmuls(" not in offsets or "vadd(" not in offsets):
        raise ValueError("Unexpected SAPIEN vertex transform")
    # The shared layout ends below byte 121440. The gather reads the low word of each int64 owner.
    source = _wide_products(source.replace(tile, layout + tile))
    source = source.replace(cached, "        if (pose_count <= 512 && valid == 128) {\n" + offsets
                            + "        } else if (pose_count <= 512) {")
    header.write_bytes(source.encode())
    return hashlib.sha256(header.read_bytes()).hexdigest()



_PACKET_LOAD = """            // Group adjacent packets of the same tile. The base scratch ends at byte 5664.
            const Tensor<float, Position::UB> geometry_batch((uint64_t)6144);
            const Tensor<int32_t, Position::UB> metadata_batch((uint64_t)11264);
            for (int32_t packet = begin; packet < end; packet += 16) {
                const int32_t count = Min(16, end - packet);
                PipeBarrier<PIPE_ALL>();
                gm_to_ub_pad(geometry_batch, geometry[view * geometry_rows * 8 + packet * 80],
                             1, count * 320, 0, 0);
                gm_to_ub_pad(metadata_batch, span_meta[view * span_rows * 8 + packet * 32],
                             1, count * 128, 0, 0);
                PipeBarrier<PIPE_ALL>();
                for (int32_t item = 0; item < count; ++item) {
                    const Tensor<float, Position::UB> geom = geometry_batch[item * 80];
                    const Tensor<int32_t, Position::UB> meta = metadata_batch[item * 32];
                    const Tensor<int32_t, Position::UB> view_8 = meta;
"""

_TILE_QUEUE = """    // Balance all cameras across vector cores. Keep partial-width rows on one core.
    for (int32_t job = core; job < div * views; job += vec_count) {
        const int32_t view = job / div;
        const int32_t work = job - view * div;
        for (int32_t local_tile = 0; local_tile < tiles_per_work; ++local_tile) {
            const int32_t linear = work * tiles_per_work + local_tile;
            const int32_t row_id = linear / tiles_x;
            const int32_t tile = mod ? linear :
                row_id * tiles_x + (linear % tiles_x + row_id) % tiles_x;
"""


def configure_tiles(project):
    """Coalesce packet DMA while preserving per-tile order and FP32 divisions."""
    from textwrap import indent

    header = project / "op_kernel/robocasa_batch_raster_tiles_linear_vec.h"
    source = header.read_text()

    def replace_between(first, stop, body):
        nonlocal source
        if source.count(first) != 1 or source.count(stop) != 1:
            raise ValueError("Unexpected SAPIEN tile raster layout")
        start = source.index(first)
        source = source[:start] + body + source[source.index(stop, start):]

    replace_between("    const int32_t view = ascrip", "    const Tensor<float, Position::UB> xs",
                    "    const int32_t vec_count = GetVecNum();\n")
    replace_between("    for (int32_t work = idiv_1;", "            const int32_t tile_x =", _TILE_QUEUE)
    replace_between("    SEvent<PIPE_MTE2, PIPE_S,", "    SEvent<PIPE_V, PIPE_S, 0, 0>", "")
    replace_between("                ev_mte2_s_ready_1.set();", "                ev_v_s_ready_d1_1.set();", "")
    start = "                PipeBarrier<PIPE_V>();  // c220: V-V hazard #121"
    end = "                ev_v_mte2_valid_1.set();"
    inner = source[source.index(start):source.index(end)]
    replace_between("            for (int32_t packet = begin;", "            ev_v_s_ready_d0_1.set();",
                    _PACKET_LOAD + indent(inner, "    ") + "                }\n            }\n")
    header.write_bytes(source.encode())
    return hashlib.sha256(header.read_bytes()).hexdigest()


def configure_binning(project):
    """Reject empty candidates earlier and pack up to 48 tile columns from one row scan."""
    kernels = project / "op_kernel"
    clip = kernels / "robocasa_batch_clip_project_groups_vec.h"
    pack = kernels / "robocasa_batch_pack_tile_spans_vec.h"
    projection = clip.read_text()
    spans = pack.read_text()

    def between(text, first, stop, body):
        if text.count(first) != 1 or text.count(stop) != 1:
            raise ValueError("Unexpected SAPIEN binning layout")
        start = text.index(first)
        return text[:start] + body + text[text.index(stop, start):]

    # Cull with the original signed product, preserving per-view exemptions.
    # Delaying Y loads also avoids them when the X interval has no sample center.
    projection = between(projection, "                    const float ua = projected.load(candidate);",
                         "                    const float x = max(", """                    const float area_1 = projected.load(1152 + candidate);
                    if (area_1 == 0.0f) continue;
                    if (area_1 * cull > 0.0f && (!cmp || exempt.load(add_63) == 0)) continue;
                    const float ua = projected.load(candidate);
                    const float ub = projected.load(256 + candidate);
                    const float ud = projected.load(512 + candidate);
""")
    projection = between(projection, "                    const int32_t xmax = (int32_t)(xmax_state);",
                         "                    const float x_2 = max(", """                    const int32_t xmax = xmax_state;
                    if (xmin > xmax) continue;
                    const float va = projected.load(128 + candidate);
                    const float vb = projected.load(384 + candidate);
                    const float vd = projected.load(640 + candidate);
""")
    projection = between(projection, "                    const bool cmp_13 = area_1 != 0.0f;",
                         "                    const Tensor<float, Position::UB> poly(",
                         "                    if (ymin > ymax) continue;\n")

    # Each column owns four packets, each with 80 geometry and 32 metadata words.
    # Reserve two 64-word cursors at 8192, then 61440 + 24576 bytes of packets.
    replacements = (
        ("cursor((uint64_t)(8320))", "cursor((uint64_t)(8448))"),
        ("gbuf((uint64_t)(8448))", "gbuf((uint64_t)(8704))"),
        ("mbuf((uint64_t)(49408))", "mbuf((uint64_t)(70144))"),
        ("tiles_x / 32;", "tiles_x / 48;"),
        ("tiles_x % 32;", "tiles_x % 48;"),
        ("(work - (row * groups)) * 32;", "(work - (row * groups)) * 48;"),
        ("Min(first + 32, tiles_x)", "Min(first + 48, tiles_x)"),
    )
    for old, new in replacements:
        if spans.count(old) != 1:
            raise ValueError("Unexpected SAPIEN span buffer layout")
        spans = spans.replace(old, new)
    # Each repeat addresses one vertex of 64 candidates. XY planes are 256
    # floats apart, while consecutive depth planes are only 128 floats apart.
    projection = between(projection, "                const Tensor<float, Position::UB> u = projected;",
                         "                const Tensor<float, Position::UB> slope(", """                SetMaskCount();
                SetVectorMask(192);
                for (int part = 0; part < 128; part += 64) {
                    vmuls(projected[part].ptr(), projected[part].ptr(), (float)(fx), (uint8_t)3, (uint16_t)1, (uint16_t)1, (uint16_t)32, (uint16_t)32);
                    vmuls(projected[128 + part].ptr(), projected[128 + part].ptr(), (float)(fy), (uint8_t)3, (uint16_t)1, (uint16_t)1, (uint16_t)32, (uint16_t)32);
                }
                PipeBarrier<PIPE_V>();
                for (int part = 0; part < 128; part += 64) {
                    vdiv(projected[part].ptr(), projected[part].ptr(),
                         projected[768 + part].ptr(), 3, 1, 1, 1, 32, 32, 16);
                    vdiv(projected[128 + part].ptr(), projected[128 + part].ptr(),
                         projected[768 + part].ptr(), 3, 1, 1, 1, 32, 32, 16);
                }
                PipeBarrier<PIPE_V>();
                for (int part = 0; part < 128; part += 64) {
                    vadds(projected[part].ptr(), projected[part].ptr(), (float)(cx), (uint8_t)3, (uint16_t)1, (uint16_t)1, (uint16_t)32, (uint16_t)32);
                    vadds(projected[128 + part].ptr(), projected[128 + part].ptr(), (float)(cy), (uint8_t)3, (uint16_t)1, (uint16_t)1, (uint16_t)32, (uint16_t)32);
                }
                SetMaskNorm();
                ResetMask();
                PipeBarrier<PIPE_V>();
""")
    # The area calculation has consumed all four 128-float scratch planes.
    # Reuse them for XY bounds, retaining the scalar pixel-center rounding rule.
    projection = between(projection, "                const Tensor<float, Position::UB> view_31 = projected[1280];",
                         "                int32_t emitted_3_state =", """                SetMaskCount();
                SetVectorMask(128);
                vdiv(projected[1280].ptr(), ones.ptr(), area.ptr(), 2, 1, 1, 1, 8, 8, 8);
                SetVectorMask(256);
                vmin(work.ptr(), projected[256].ptr(), projected[512].ptr(), 4, 1, 1, 1, 8, 8, 8);
                vmax(work[256].ptr(), projected[256].ptr(), projected[512].ptr(), 4, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vmin(work.ptr(), projected.ptr(), work.ptr(), 4, 1, 1, 1, 8, 8, 8);
                vmax(work[256].ptr(), projected.ptr(), work[256].ptr(), 4, 1, 1, 1, 8, 8, 8);
                SetMaskNorm();
                ResetMask();
                PipeBarrier<PIPE_ALL>();
""")
    for index, axis in enumerate("uv"):
        for kind, base in (("min", 0), ("max", 256)):
            expr = f"{kind}((float)({axis}a), (float)({kind}((float)({axis}b), (float)({axis}d))))"
            if projection.count(expr) != 1:
                raise ValueError("Unexpected projection bound")
            projection = projection.replace(expr, f"work.load({base + 128 * index} + candidate)")
    projection = between(projection, "                    const float ua = projected.load(candidate);",
                         "                    const float x = max(", "")
    projection = between(projection, "                    const float va = projected.load(128 + candidate);",
                         "                    const float x_2 = max(", "")
    projection = between(projection, "                    const bool clip_needed = gl8",
                         "                    int size = 3;", """                    const bool clip_needed = gl8 && (work.load(candidate) < 0 ||
                        work.load(128 + candidate) < 0 || work.load(256 + candidate) > width ||
                        work.load(384 + candidate) > height);
""")

    # A tile column owns its ring exclusively. At the tail no other column
    # reuses its packets. Drain writes once before the next row reuses UB.
    tail = spans.index("        for (int32_t col_5 = first;")
    last = spans.rindex("                PipeBarrier<PIPE_ALL>();")
    if last < tail or spans[tail:].count("PipeBarrier<PIPE_ALL>();") != 2:
        raise ValueError("Unexpected SAPIEN span tail fences")
    end = spans.index("\n", last)
    spans = spans[:last] + spans[end+1:]
    row_end = spans.rindex("\n    }")
    spans = spans[:row_end] + "\n        PipeBarrier<PIPE_ALL>();" + spans[row_end:]

    # Schedule entire rows across views. Each row still owns its packet cursors.
    spans = between(spans, "    const int32_t view = ascrip", "    const Tensor<int32_t, Position::UB> batch",
                    "    const int32_t vec_count = GetVecNum();\n")
    spans = between(spans, "    const int32_t entry_count =", "    const int32_t idiv_25 =", "")
    spans = between(spans, "    for (int32_t work = idiv_1;", "        const int32_t row = work / groups;",
                    """    for (int32_t job = core; job < mul_1 * views; job += vec_count) {
        const int32_t view = job / mul_1;
        const int32_t work = job - view * mul_1;
        const int32_t entry_count = Min(entry_extent.load(view * 8), entry_capacity);
        const int32_t blocks = (entry_count + 255) / 256;
""")
    clip.write_bytes(projection.encode())
    pack.write_bytes(spans.encode())
    return {key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in (("clip", clip), ("pack", pack))}
