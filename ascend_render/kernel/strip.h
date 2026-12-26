// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapted for Steward projection and strip rasterization.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "kernel_operator.h"

namespace steward {

// NOTE: Do NOT attach alignas(16) to device value structs: DaVinci c220 AIV scalar codegen
// miscompiles 16-byte aligned struct copies by duplicating the upper 64 bits into the lower 64 bits.
struct SpatialRTAscendCam {
    float eye[3];
    float pad0;
    float fwd[3];
    float pad1;
    float right[3];
    float pad2;
    float up[3];
    float focal;
    int32_t bg_idx;
    int32_t world_idx;
    int32_t pad3[2];
};

struct SpatialRTAscendProjVert {
    float sx;
    float sy;
    float inv_z;
    float z_cm;
    float r;
    float g;
    float b;
    float pad;
};

// Packed 64-byte kernel launch parameter descriptor (32-byte aligned for MTE2 UB DMA)
struct alignas(64) SpatialRTAscendParams {
    int32_t P;
    int32_t S;
    int32_t N_cams;
    int32_t V;
    int32_t T;
    int32_t L;
    int32_t W;
    int32_t H;
    int32_t tiles_x;
    int32_t tiles_y;
    int32_t shadow_mode;
    int32_t mode;
    int32_t cams_per_world;
    int32_t aiv_cores;
    float fov_deg;
    float exp_scale;
};

// Preorder BVH, paired with Scene in renderer/strip.py. Offsets count elements.
// Two trailing words are reserved to keep the 48-byte node layout.
struct Node {
    float x, y, z, r;
    int32_t end, link, vertex, vertices, face, count, reserved[2];
};
static_assert(sizeof(Node) == 48, "mesh node ABI");
static_assert(sizeof(SpatialRTAscendParams) == 64, "kernel parameter ABI");

__aicore__ inline bool intersects(float s, float z, float r, float f, float lo, float hi) {
    // Conservative support along two unnormalised frustum plane normals.
    return s * f - lo * z >= -r * (f + (0.5f/f)*lo*lo) &&
           s * f - hi * z <=  r * (f + (0.5f/f)*hi*hi);
}

__aicore__ inline SpatialRTAscendCam camera_at(__gm__ const float* cameras, int view) {
    SpatialRTAscendCam cam{};
    auto cp = cameras + view * 13;
    for (int j = 0; j < 3; ++j) {
        cam.eye[j] = cp[j];
        cam.right[j] = cp[3+j];
        cam.up[j] = cp[6+j];
        cam.fwd[j] = cp[9+j];
    }
    cam.focal = cp[12];
    return cam;
}

struct AscFloat3 {
    float x, y, z;
};

struct AscFloat4 {
    float x, y, z, w;
};

struct AscSharedTri {
    float x0, y0, z0, r0, g0, b0;
    float x1, y1, z1, r1, g1, b1;
    float x2, y2, z2, r2, g2, b2;
    float inv_area;
};

__aicore__ inline float asc_fabsf(float x) {
    return (x < 0.0f) ? -x : x;
}

__aicore__ inline float asc_fminf(float a, float b) {
    return (a < b) ? a : b;
}

__aicore__ inline float asc_fmaxf(float a, float b) {
    return (a > b) ? a : b;
}

__aicore__ inline int32_t asc_imin(int32_t a, int32_t b) {
    return (a < b) ? a : b;
}

__aicore__ inline int32_t asc_imax(int32_t a, int32_t b) {
    return (a > b) ? a : b;
}

__aicore__ inline float asc_floorf(float x) {
    if (asc_fabsf(x) >= 8388608.0f) {
        return x;
    }
    int32_t i = static_cast<int32_t>(x);
    float fi = static_cast<float>(i);
    return (x < fi) ? (fi - 1.0f) : fi;
}

__aicore__ inline AscFloat3 f3_add(AscFloat3 a, AscFloat3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__aicore__ inline AscFloat3 f3_mul(AscFloat3 a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}

__aicore__ inline AscFloat3 f3_cross(AscFloat3 a, AscFloat3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

__aicore__ inline AscFloat3 spatialrt_quat_rotate(AscFloat4 q, AscFloat3 v) {
    AscFloat3 qv = {q.x, q.y, q.z};
    AscFloat3 tt = f3_mul(f3_cross(qv, v), 2.0f);
    return f3_add(v, f3_add(f3_mul(tt, q.w), f3_cross(qv, tt)));
}

__aicore__ inline SpatialRTAscendProjVert load_pv(__ubuf__ const float* vertices, int32_t idx) {
    auto p = vertices + size_t(idx) * 8;
    return {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
}

__aicore__ inline AscSharedTri make_shared_tri(
    const SpatialRTAscendProjVert& a_in,
    const SpatialRTAscendProjVert& b_in,
    const SpatialRTAscendProjVert& c_in
) {
    SpatialRTAscendProjVert a = a_in;
    SpatialRTAscendProjVert b = b_in;
    SpatialRTAscendProjVert c = c_in;
    float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
    if (area < 0.0f) {
        SpatialRTAscendProjVert tmp = b; b = c; c = tmp;
        area = -area;
    }
    AscSharedTri st;
    st.x0 = a.sx; st.y0 = a.sy; st.z0 = a.inv_z; st.r0 = a.r; st.g0 = a.g; st.b0 = a.b;
    st.x1 = b.sx; st.y1 = b.sy; st.z1 = b.inv_z; st.r1 = b.r; st.g1 = b.g; st.b1 = b.b;
    st.x2 = c.sx; st.y2 = c.sy; st.z2 = c.inv_z; st.r2 = c.r; st.g2 = c.g; st.b2 = c.b;
    st.inv_area = (area > 1e-6f) ? (1.0f / area) : 0.0f;
    return st;
}

constexpr int32_t VEC_N = 256;  // one 16 x 16 tile

__aicore__ inline void SetMask64() {
    if ASCEND_IS_AIV {
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

__aicore__ inline void VAdds4(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& s, float v) {
    AscendC::Adds<float, false>(d, s, v, 64ull, 4, {1, 1, 8, 8});
}

__aicore__ inline void VDup4(const AscendC::LocalTensor<float>& d, float v) {
    AscendC::Duplicate<float, false>(d, v, 64ull, 4, 1, 8);
}

__aicore__ inline void vec_rcp_nr_var(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& x,
    const AscendC::LocalTensor<float>& tmp,
    uint8_t reps
) {
    AscendC::Reciprocal<float, false>(dst, x, 64ull, reps, {1, 1, 8, 8});
    AscendC::Mul<float, false>(tmp, x, dst, 64ull, reps, {1, 1, 1, 8, 8, 8});
    AscendC::Muls<float, false>(tmp, tmp, -1.0f, 64ull, reps, {1, 1, 8, 8});
    AscendC::Adds<float, false>(tmp, tmp, 2.0f, 64ull, reps, {1, 1, 8, 8});
    AscendC::Mul<float, false>(dst, dst, tmp, 64ull, reps, {1, 1, 1, 8, 8, 8});
}

__aicore__ inline void vec_rsqrt_nr_var(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& x,
    const AscendC::LocalTensor<float>& tmp,
    uint8_t reps
) {
    AscendC::Rsqrt<float, false>(dst, x, 64ull, reps, {1, 1, 8, 8});
    AscendC::Mul<float, false>(tmp, dst, dst, 64ull, reps, {1, 1, 1, 8, 8, 8});
    AscendC::Mul<float, false>(tmp, tmp, x, 64ull, reps, {1, 1, 1, 8, 8, 8});
    AscendC::Muls<float, false>(tmp, tmp, -0.5f, 64ull, reps, {1, 1, 8, 8});
    AscendC::Adds<float, false>(tmp, tmp, 1.5f, 64ull, reps, {1, 1, 8, 8});
    AscendC::Mul<float, false>(dst, dst, tmp, 64ull, reps, {1, 1, 1, 8, 8, 8});
}

// 16 FP32 work planes, tile coordinates, zero vector and the persistent compare mask.
constexpr uint32_t VEC_SCRATCH_BYTES = 16 * 1024 + 2 * 1024 + 256 + 64 + 32;
struct VecScratchFile {
    AscendC::LocalTensor<float> v[16], lx_base, ly_base, c_zero_64;
    AscendC::LocalTensor<uint8_t> cmpmask_u8;
    AscendC::LocalTensor<uint32_t> cmpmask_p;

    __aicore__ inline void init(AscendC::TBuf<AscendC::TPosition::VECCALC>& buf) {
        for (int i = 0; i < 16; ++i)
            v[i] = buf.GetWithOffset<float>(VEC_N, static_cast<uint32_t>(i) * 1024u);
        lx_base = buf.GetWithOffset<float>(VEC_N, 16384);
        ly_base = buf.GetWithOffset<float>(VEC_N, 17408);
        c_zero_64 = buf.GetWithOffset<float>(64, 18432);
        cmpmask_u8 = buf.GetWithOffset<uint8_t>(64, 18688);
        cmpmask_p = buf.GetWithOffset<uint32_t>(8, 18752);
        for (uint32_t i = 0; i < VEC_N; ++i) {
            lx_base.SetValue(i, static_cast<float>(static_cast<int32_t>(i & 15u)) + 0.5f);
            ly_base.SetValue(i, static_cast<float>(static_cast<int32_t>(i >> 4u)) + 0.5f);
        }
        AscendC::SetMaskNorm();
        SetMask64();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Duplicate<float, false>(c_zero_64, 0.0f, 64ull, 1, 1, 8);
        // Bind the mask buffer once for all variable-length compare/select pairs.
        uint32_t mask_ub_addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(
            reinterpret_cast<__ubuf__ uint8_t*>(cmpmask_u8.GetPhyAddr())));
        if ASCEND_IS_AIV {
            set_vector_mask(0ULL, 0xFFULL);
        }
        AscendC::Duplicate<uint32_t, false>(cmpmask_p, mask_ub_addr, 8ull, 1, 1, 8);
        SetMask64();
        AscendC::PipeBarrier<PIPE_V>();
        if ASCEND_IS_AIV {
            set_cmpmask(reinterpret_cast<__ubuf__ uint32_t*>(cmpmask_p.GetPhyAddr()));
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
};

__aicore__ inline void VCmpVar(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b,
    AscendC::CMPMODE mode,
    uint8_t reps
) {
    AscendC::Compare<float, uint8_t, false>(sf.cmpmask_u8, a, b, mode, 64ull, reps, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VCmpBC1_Var(
    VecScratchFile& sf,
    const AscendC::LocalTensor<float>& a,
    const AscendC::LocalTensor<float>& b_64,
    AscendC::CMPMODE mode,
    uint8_t reps
) {
    AscendC::Compare<float, uint8_t, false>(sf.cmpmask_u8, a, b_64, mode, 64ull, reps, {1, 1, 1, 8, 8, 0});
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void VSelVar(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false,
    uint8_t reps
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true, sel_false, reps, {1, 1, 1, 8, 8, 8});
}

__aicore__ inline void VSelBC1_Var(
    const AscendC::LocalTensor<float>& dst,
    const AscendC::LocalTensor<float>& sel_true,
    const AscendC::LocalTensor<float>& sel_false_64,
    uint8_t reps
) {
    AscendC::Select<float, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE>(
        dst, sel_true, sel_false_64, reps, {1, 1, 1, 8, 8, 0});
}

}  // namespace steward
