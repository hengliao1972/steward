#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

namespace sapien_pbr {

// ============================================================================================
// Compile-time 32B-aligned UB memory layout (total strictly <= 180 KB out of 192 KB)
// ============================================================================================
constexpr uint64_t VEC_B = 256;  // 64 x float/int32/uint32 = 256 bytes

// Group A: Persistent per-core buffers across tiles
constexpr uint64_t OFF_SMALL_MIP    = 0;                                // 65536 B (4096 * 4 floats)
constexpr uint64_t OFF_SHADOW_TILE  = OFF_SMALL_MIP + 65536;            // 16384 B (64 * 64 floats)
constexpr uint64_t OFF_ENT_CACHE    = OFF_SHADOW_TILE + 16384;          // 24576 B (256 * 24 floats)
constexpr uint64_t OFF_MIP_META     = OFF_ENT_CACHE + 24576;            // 16384 B (512 * 4 int64)
constexpr uint64_t OFF_LIGHTS       = OFF_MIP_META + 16384;             //   1536 B (16 * 24 float)
constexpr uint64_t OFF_AMBIENT      = OFF_LIGHTS + 1536;                 //    32 B (8 float)
constexpr uint64_t OFF_CAM          = OFF_AMBIENT + 32;                 //    32 B (8 float)
constexpr uint64_t OFF_TWC          = OFF_CAM + 32;                     //    64 B (16 float)
constexpr uint64_t OFF_LVP          = OFF_TWC + 64;                     //    64 B (16 float)
constexpr uint64_t OFF_INTERLEAVE   = OFF_LVP + 64;                     //   768 B (192 uint32)
constexpr uint64_t OFF_EVEN_U32     = OFF_INTERLEAVE + 768;             //   256 B (64 uint32)
constexpr uint64_t OFF_ZEROS        = OFF_EVEN_U32 + 256;               //   256 B (64 float)
constexpr uint64_t OFF_ONES         = OFF_ZEROS + 256;                  //   256 B (64 float)
constexpr uint64_t OFF_THIRDS       = OFF_ONES + 256;                   //   256 B (64 float)
constexpr uint64_t OFF_GROUP_A_END  = OFF_THIRDS + 256;                 // 126400 B

// Group B: Aliased Stage 1 (triangle/entity staging) / Stage 2 (2D texture & shadow patch)
constexpr uint64_t OFF_ALIAS        = OFF_GROUP_A_END;                  // 126400
constexpr uint64_t OFF_ALIAS_BYTES  = 23552;                            // 1472 texels x 4 floats
// Stage 0 view init
constexpr uint64_t OFF_POSE_INIT    = OFF_ALIAS;                        // 2048 B (32 * 16 float)
// Stage 1 unique triangle tables
constexpr uint64_t OFF_TMETA_U      = OFF_ALIAS;                        // 2048 B (64 * 8 int32)
constexpr uint64_t OFF_MATF_U       = OFF_ALIAS + 2048;                 // 6144 B (64 * 24 float)
constexpr uint64_t OFF_VTRI_U       = OFF_ALIAS + 8192;                 // 6144 B (64 * 24 float)
constexpr uint64_t OFF_TE_U         = OFF_ALIAS + 14336;                // 2048 B (64 * 8 int32)
constexpr uint64_t OFF_POSE_STAGE   = OFF_ALIAS + 16384;                // 4096 B (64 * 16 float)
// Stage 2 texture / shadow fallback patch
constexpr uint64_t OFF_TEX_PATCH    = OFF_ALIAS;                        // 23552 B
constexpr uint64_t TEX_PATCH_MAX_TEXELS = OFF_ALIAS_BYTES / 16;

// Group C: Per-tile persistent/working buffers
constexpr uint64_t OFF_TILE         = OFF_ALIAS + OFF_ALIAS_BYTES;      // 149952
constexpr uint64_t OFF_IDS          = OFF_TILE;                         // 256 B
constexpr uint64_t OFF_Z64          = OFF_IDS + 256;                    // 512 B
constexpr uint64_t OFF_ZBUF         = OFF_Z64 + 512;                    // 256 B
constexpr uint64_t OFF_RX           = OFF_ZBUF + 256;                   // 256 B
constexpr uint64_t OFF_RY           = OFF_RX + 256;                     // 256 B
constexpr uint64_t OFF_U_OFF96      = OFF_RY + 256;                     // 256 B
constexpr uint64_t OFF_U_OFF32      = OFF_U_OFF96 + 256;                // 256 B
constexpr uint64_t OFF_U_OFF4       = OFF_U_OFF32 + 256;                // 256 B
constexpr uint64_t OFF_U_SEQ96      = OFF_U_OFF4 + 256;                 // 256 B
constexpr uint64_t OFF_U_SEQ32      = OFF_U_SEQ96 + 256;                // 256 B
constexpr uint64_t OFF_U_SEQ_ENT    = OFF_U_SEQ32 + 256;                // 256 B
constexpr uint64_t OFF_MASKS        = OFF_U_SEQ_ENT + 256;              // 256 B (8 x 32B mask slots)
constexpr uint64_t OFF_TB           = OFF_MASKS + 256;                  // 256 B
constexpr uint64_t OFF_TR           = OFF_TB + 256;                     // 256 B
constexpr uint64_t OFF_TM           = OFF_TR + 256;                     // 256 B
constexpr uint64_t OFF_TN           = OFF_TM + 256;                     // 256 B
constexpr uint64_t OFF_TE           = OFF_TN + 256;                     // 256 B
constexpr uint64_t OFF_PC           = OFF_TE + 256;                     // 3 * 256 B
constexpr uint64_t OFF_C            = OFF_PC + 3 * VEC_B;               // 3 * 256 B
constexpr uint64_t OFF_UV           = OFF_C + 3 * VEC_B;                // 2 * 256 B
constexpr uint64_t OFF_DUV          = OFF_UV + 2 * VEC_B;               // 4 * 256 B
constexpr uint64_t OFF_ROUGH        = OFF_DUV + 4 * VEC_B;              // 256 B
constexpr uint64_t OFF_METAL        = OFF_ROUGH + VEC_B;                // 256 B
constexpr uint64_t OFF_SPEC         = OFF_METAL + VEC_B;                // 256 B
constexpr uint64_t OFF_EMIS         = OFF_SPEC + VEC_B;                 // 3 * 256 B
constexpr uint64_t OFF_NW           = OFF_EMIS + 3 * VEC_B;             // 3 * 256 B
constexpr uint64_t OFF_ALB          = OFF_NW + 3 * VEC_B;               // 3 * 256 B
constexpr uint64_t OFF_P_GEOM       = OFF_ALB + 3 * VEC_B;              // 23 * 256 B (pa:3, u1:3, u2:3, nrm:3, npa:1, tw:3, bw:3, duv1:2, duv2:2)
constexpr uint64_t OFF_SCRATCH      = OFF_P_GEOM + 23 * VEC_B;          // 12 * 256 B (3072 B, also holds final outputs)
constexpr uint64_t OFF_STAGE23      = OFF_SCRATCH + 12 * VEC_B;

// Stage 2 / 3 buffers starting at OFF_STAGE23 (live ONLY after Stage 1 finishes!)
// Note: Stage 1 uses this region for u-space intermediates & entity fallback!
constexpr uint64_t OFF_OUT_RGB      = OFF_STAGE23;                      // 3 * 256 B (768 B contiguous R,G,B)
constexpr uint64_t OFF_XW           = OFF_OUT_RGB + 3 * VEC_B;          // 3 * 256 B
constexpr uint64_t OFF_VD           = OFF_XW + 3 * VEC_B;               // 3 * 256 B
constexpr uint64_t OFF_F0           = OFF_VD + 3 * VEC_B;               // 3 * 256 B
constexpr uint64_t OFF_DA           = OFF_F0 + 3 * VEC_B;               // 3 * 256 B
constexpr uint64_t OFF_BRDF         = OFF_DA + 3 * VEC_B;               // 5 * 256 B (NoV, a2, k, v_term, shadow_vis)
// Texture / shadow working vectors (only needed in Stage 2 before lighting loop, or shadow before lighting)
constexpr uint64_t OFF_TEX_WORK     = OFF_BRDF + 5 * VEC_B;
constexpr uint64_t OFF_MIP_META_TMP = OFF_TEX_WORK;                     // 2048 B (64 * 4 int64)
constexpr uint64_t OFF_TW_F         = OFF_MIP_META_TMP + 2048;          // 256 B
constexpr uint64_t OFF_TH_F         = OFF_TW_F + VEC_B;                 // 256 B
constexpr uint64_t OFF_MAXL_F       = OFF_TH_F + VEC_B;                 // 256 B
constexpr uint64_t OFF_L0_I         = OFF_MAXL_F + VEC_B;               // 256 B
constexpr uint64_t OFF_L1_I         = OFF_L0_I + VEC_B;                 // 256 B
constexpr uint64_t OFF_FRAC_F       = OFF_L1_I + VEC_B;                 // 256 B
constexpr uint64_t OFF_LOD_F        = OFF_FRAC_F + VEC_B;               // 256 B
constexpr uint64_t OFF_X0_I         = OFF_LOD_F + VEC_B;                // 256 B
constexpr uint64_t OFF_Y0_I         = OFF_X0_I + VEC_B;                 // 256 B
constexpr uint64_t OFF_AX_F         = OFF_Y0_I + VEC_B;                 // 256 B
constexpr uint64_t OFF_AY_F         = OFF_AX_F + VEC_B;                 // 256 B
constexpr uint64_t OFF_TEX_OFF      = OFF_AY_F + VEC_B;                 // 4 * 256 B (off00, off01, off10, off11)
constexpr uint64_t OFF_TAPS         = OFF_TEX_OFF + 4 * VEC_B;          // 12 * 256 B (p00..p11 x RGB)
constexpr uint64_t OFF_STAGE23_END  = OFF_TAPS + 12 * VEC_B;

// Stage 1 aliased region inside OFF_STAGE23 (max size 6144 B + 12 * 256 B = 9216 B <= OFF_STAGE23_END - OFF_STAGE23)
constexpr uint64_t OFF_ENT_U        = OFF_STAGE23;                      // 6144 B (64 * 24 float, used only when tobj >= 256)
constexpr uint64_t OFF_U_WORK       = OFF_ENT_U + 6144;                 // 24 * 256 B (6144 B for u-space geom)
constexpr uint64_t OFF_STAGE1_END   = OFF_U_WORK + 24 * VEC_B;

constexpr uint64_t UB_TOTAL_BYTES   = (OFF_STAGE23_END > OFF_STAGE1_END) ? OFF_STAGE23_END : OFF_STAGE1_END;

static_assert(OFF_SMALL_MIP % 32 == 0, "UB misalignment");
static_assert(OFF_SHADOW_TILE % 32 == 0, "UB misalignment");
static_assert(OFF_ENT_CACHE % 32 == 0, "UB misalignment");
static_assert(OFF_MIP_META % 32 == 0, "UB misalignment");
static_assert(OFF_ALIAS % 32 == 0, "UB misalignment");
static_assert(OFF_TILE % 32 == 0, "UB misalignment");
static_assert(OFF_STAGE23 % 32 == 0, "UB misalignment");
static_assert(UB_TOTAL_BYTES <= 184320ULL, "Total UB exceeds 180 KB safety limit");

// Mask slot indices inside OFF_MASKS
constexpr int32_t MSK_HIT    = 0;
constexpr int32_t MSK_GOOD   = 1;
constexpr int32_t MSK_GOODN  = 2;
constexpr int32_t MSK_SH     = 3;
constexpr int32_t MSK_TMP0   = 4;
constexpr int32_t MSK_TMP1   = 5;
constexpr int32_t MSK_TB     = 6;
constexpr int32_t MSK_EXTRA  = 7;

// ============================================================================================
// Concise 64-lane & 192-lane dav-c220 vector helpers
// ============================================================================================
__aicore__ inline Tensor<float, Position::UB> ub_f(uint64_t addr) { return Tensor<float, Position::UB>(addr); }
__aicore__ inline Tensor<int32_t, Position::UB> ub_i(uint64_t addr) { return Tensor<int32_t, Position::UB>(addr); }
__aicore__ inline Tensor<uint32_t, Position::UB> ub_u(uint64_t addr) { return Tensor<uint32_t, Position::UB>(addr); }
__aicore__ inline Tensor<uint64_t, Position::UB> ub_m(int32_t slot) { return Tensor<uint64_t, Position::UB>(OFF_MASKS + (uint64_t)slot * 32ULL); }

__aicore__ inline void set_mask_u64(int32_t slot, uint64_t val)
{
    ub_m(slot).store(0, val);
    ub_m(slot).store(1, 0ULL);
}

__aicore__ inline void v_dup_64(uint64_t dst, float val)
{
    ResetMask();
    vector_dup(ub_f(dst).ptr(), val, (uint8_t)1, (uint16_t)1, 1, (uint8_t)8, 0);
}

__aicore__ inline void v_dup_i32_64(uint64_t dst, int32_t val)
{
    ResetMask();
    vector_dup(ub_i(dst).ptr(), val, (uint8_t)1, (uint16_t)1, 1, (uint8_t)8, 0);
}

__aicore__ inline void v_copy_64(uint64_t dst, uint64_t src)
{
    ub_to_ub(ub_f(dst), ub_f(src), 1, 8, 0, 0);
}

__aicore__ inline void v_add_64(uint64_t dst, uint64_t a, uint64_t b)
{
    ResetMask();
    vadd(ub_f(dst).ptr(), ub_f(a).ptr(), ub_f(b).ptr(), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_sub_64(uint64_t dst, uint64_t a, uint64_t b)
{
    ResetMask();
    vsub(ub_f(dst).ptr(), ub_f(a).ptr(), ub_f(b).ptr(), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_mul_64(uint64_t dst, uint64_t a, uint64_t b)
{
    ResetMask();
    vmul(ub_f(dst).ptr(), ub_f(a).ptr(), ub_f(b).ptr(), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_mla_64(uint64_t dst, uint64_t a, uint64_t b)
{
    ResetMask();
    vmla(ub_f(dst).ptr(), ub_f(a).ptr(), ub_f(b).ptr(), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_div_64(uint64_t dst, uint64_t a, uint64_t b)
{
    ResetMask();
    vdiv(ub_f(dst).ptr(), ub_f(a).ptr(), ub_f(b).ptr(), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_adds_64(uint64_t dst, uint64_t a, float s)
{
    ResetMask();
    vadds(ub_f(dst).ptr(), ub_f(a).ptr(), s, (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);
}

__aicore__ inline void v_muls_64(uint64_t dst, uint64_t a, float s)
{
    ResetMask();
    vmuls(ub_f(dst).ptr(), ub_f(a).ptr(), s, (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);
}

__aicore__ inline void v_axpy_64(uint64_t dst, uint64_t a, float s)
{
    ResetMask();
    vaxpy(ub_f(dst).ptr(), ub_f(a).ptr(), s, (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_max_64(uint64_t dst, uint64_t a, uint64_t b)
{
    ResetMask();
    vmax(ub_f(dst).ptr(), ub_f(a).ptr(), ub_f(b).ptr(), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_min_64(uint64_t dst, uint64_t a, uint64_t b)
{
    ResetMask();
    vmin(ub_f(dst).ptr(), ub_f(a).ptr(), ub_f(b).ptr(), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_maxs_64(uint64_t dst, uint64_t a, float s)
{
    ResetMask();
    vmaxs(ub_f(dst).ptr(), ub_f(a).ptr(), s, (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);
}

__aicore__ inline void v_mins_64(uint64_t dst, uint64_t a, float s)
{
    ResetMask();
    vmins(ub_f(dst).ptr(), ub_f(a).ptr(), s, (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);
}

__aicore__ inline void v_abs_64(uint64_t dst, uint64_t a)
{
    ResetMask();
    vabs(ub_f(dst).ptr(), ub_f(a).ptr(), (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_sqrt_64(uint64_t dst, uint64_t a)
{
    ResetMask();
    vsqrt(ub_f(dst).ptr(), ub_f(a).ptr(), (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_ln_64(uint64_t dst, uint64_t a)
{
    ResetMask();
    vln(ub_f(dst).ptr(), ub_f(a).ptr(), (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_exp_64(uint64_t dst, uint64_t a)
{
    ResetMask();
    vexp(ub_f(dst).ptr(), ub_f(a).ptr(), (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);
}

__aicore__ inline void v_gather_64(uint64_t dst, uint64_t offsets, uint64_t base_addr)
{
    ResetMask();
    vgather((__ubuf__ uint32_t*)ub_u(dst).ptr(), ub_u(offsets).ptr(), (uint32_t)base_addr, (uint16_t)0, (uint8_t)1);
}

__aicore__ inline void v_sel_64(uint64_t dst, int32_t mask_slot, uint64_t src_true, uint64_t src_false)
{
    PipeBarrier<PIPE_V>();
    set_cmpmask((__ubuf__ uint8_t*)(OFF_MASKS + (uint64_t)mask_slot * 32ULL));
    PipeBarrier<PIPE_V>();
    ResetMask();
    vsel(ub_f(dst).ptr(), ub_f(src_true).ptr(), ub_f(src_false).ptr(),
         (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);
}

__aicore__ inline void v_clamp_64(uint64_t dst, uint64_t src, float lo, float hi)
{
    v_maxs_64(dst, src, lo);
    PipeBarrier<PIPE_V>();
    v_mins_64(dst, dst, hi);
}

__aicore__ inline void v_dot3_64(uint64_t dst, uint64_t ax, uint64_t ay, uint64_t az,
                                 uint64_t bx, uint64_t by, uint64_t bz)
{
    v_mul_64(dst, ax, bx);
    PipeBarrier<PIPE_V>();
    v_mla_64(dst, ay, by);
    PipeBarrier<PIPE_V>();
    v_mla_64(dst, az, bz);
}

__aicore__ inline void v_norm3_64(uint64_t vx, uint64_t vy, uint64_t vz, uint64_t tmp)
{
    v_dot3_64(tmp, vx, vy, vz, vx, vy, vz);
    PipeBarrier<PIPE_V>();
    v_sqrt_64(tmp, tmp);
    PipeBarrier<PIPE_V>();
    v_maxs_64(tmp, tmp, 1e-12f);
    PipeBarrier<PIPE_V>();
    v_div_64(vx, vx, tmp);
    v_div_64(vy, vy, tmp);
    v_div_64(vz, vz, tmp);
}

__aicore__ inline void v_safe_rcp_64(uint64_t dst, uint64_t den, uint64_t tmp, int32_t msk_slot, float eps)
{
    v_abs_64(tmp, den);
    PipeBarrier<PIPE_V>();
    vcmpvs_gt((__ubuf__ uint8_t*)ub_m(msk_slot).ptr(), ub_f(tmp).ptr(), eps,
              (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
    v_sel_64(tmp, msk_slot, den, OFF_ONES);
    PipeBarrier<PIPE_V>();
    v_div_64(dst, OFF_ONES, tmp);
}

// ============================================================================================
// Compute entity-to-camera transform [R_ec_T(9), t_ec(3), R_obj(9)] into 24-float UB slot
// ============================================================================================
__aicore__ inline void compute_ent_xform(
    __ubuf__ float* out24, __ubuf__ const float* pose16,
    const float Rwc[3][3], const float cam_p[3])
{
    const float r00 = pose16[0], r01 = pose16[1], r02 = pose16[2], tx = pose16[3];
    const float r10 = pose16[4], r11 = pose16[5], r12 = pose16[6], ty = pose16[7];
    const float r20 = pose16[8], r21 = pose16[9], r22 = pose16[10], tz = pose16[11];

    // R_ec_T = R_obj^T @ Rwc
    out24[0] = r00 * Rwc[0][0] + r10 * Rwc[1][0] + r20 * Rwc[2][0];
    out24[1] = r00 * Rwc[0][1] + r10 * Rwc[1][1] + r20 * Rwc[2][1];
    out24[2] = r00 * Rwc[0][2] + r10 * Rwc[1][2] + r20 * Rwc[2][2];

    out24[3] = r01 * Rwc[0][0] + r11 * Rwc[1][0] + r21 * Rwc[2][0];
    out24[4] = r01 * Rwc[0][1] + r11 * Rwc[1][1] + r21 * Rwc[2][1];
    out24[5] = r01 * Rwc[0][2] + r11 * Rwc[1][2] + r21 * Rwc[2][2];

    out24[6] = r02 * Rwc[0][0] + r12 * Rwc[1][0] + r22 * Rwc[2][0];
    out24[7] = r02 * Rwc[0][1] + r12 * Rwc[1][1] + r22 * Rwc[2][1];
    out24[8] = r02 * Rwc[0][2] + r12 * Rwc[1][2] + r22 * Rwc[2][2];

    // t_ec = (t_obj - cam_p) @ Rwc
    const float dx = tx - cam_p[0];
    const float dy = ty - cam_p[1];
    const float dz = tz - cam_p[2];
    out24[9]  = dx * Rwc[0][0] + dy * Rwc[1][0] + dz * Rwc[2][0];
    out24[10] = dx * Rwc[0][1] + dy * Rwc[1][1] + dz * Rwc[2][1];
    out24[11] = dx * Rwc[0][2] + dy * Rwc[1][2] + dz * Rwc[2][2];

    // R_obj
    out24[12] = r00; out24[13] = r01; out24[14] = r02;
    out24[15] = r10; out24[16] = r11; out24[17] = r12;
    out24[18] = r20; out24[19] = r21; out24[20] = r22;
    out24[21] = tx; out24[22] = ty; out24[23] = tz;
}

// ============================================================================================
// Mip metadata lookup helper (from UB cache if <= 512, else staged via GM->UB)
// ============================================================================================
__aicore__ inline void fetch_mip_meta_row(
    int32_t mip_idx, int32_t total_mips, const GMTensor<int64_t>& mip_meta_gm,
    int32_t& out_th, int32_t& out_tw, int64_t& out_loff, int32_t& out_maxl)
{
    if (total_mips <= 512) {
        const auto m = Tensor<int64_t, Position::UB>(OFF_MIP_META);
        out_th   = (int32_t)m.load((int64_t)mip_idx * 4LL + 0LL);
        out_tw   = (int32_t)m.load((int64_t)mip_idx * 4LL + 1LL);
        out_loff = m.load((int64_t)mip_idx * 4LL + 2LL);
        out_maxl = (int32_t)m.load((int64_t)mip_idx * 4LL + 3LL);
    } else {
        const auto m = Tensor<int64_t, Position::UB>(OFF_MIP_META_TMP);
        gm_to_ub_pad(m, mip_meta_gm[(int64_t)mip_idx * 4LL], 1, 32, 0, 0);
        PipeBarrier<PIPE_ALL>();
        out_th   = (int32_t)m.load(0);
        out_tw   = (int32_t)m.load(1);
        out_loff = m.load(2);
        out_maxl = (int32_t)m.load(3);
    }
}

// ============================================================================================
// Fast DMA Bilinear Texture Sampler on buf4 (3-tier: Persistent Small-Mip, 2D BBox, Batched 32B)
// ============================================================================================
__aicore__ inline void sample_bilinear_64(
    uint64_t active_mask,
    uint64_t tex_id_ub_addr,
    uint64_t lvl_ub_addr,  // ignored if fixed_level0 == true
    bool fixed_level0,
    bool want_rgb,
    int32_t ntex,
    int32_t max_levels,
    int64_t atlas_texels,
    const GMTensor<float>& buf4,
    const GMTensor<int64_t>& mip_meta_gm,
    int32_t& cached_mip_idx,
    int32_t& sample_err,
    uint64_t out_r_addr,
    uint64_t out_g_addr,
    uint64_t out_b_addr)
{
    if (active_mask == 0ULL || ntex <= 0) return;

    const auto ub_tex_id = ub_i(tex_id_ub_addr);
    const auto ub_lvl = ub_i(lvl_ub_addr);
    const int32_t total_mips = ntex * max_levels;

    // 1. Collect unique mip_idx across active lanes & populate tw_f / th_f vectors
    int32_t u_mip_ids[64];
    int32_t u_th[64];
    int32_t u_tw[64];
    int64_t u_loff[64];
    uint8_t lane_mip_g[64];
    int32_t U_mip = 0;

    // Fast small-N open-addressed hash table for up to 64 mip_idx
    int32_t ht_k[128];
    uint8_t ht_v[128];
    for (int32_t h = 0; h < 128; ++h) ht_k[h] = -1;

    for (int32_t i = 0; i < 64; ++i) {
        if ((active_mask >> i) & 1ULL) {
            int32_t tid = ub_tex_id.load(i);
            int32_t lv = fixed_level0 ? 0 : ub_lvl.load(i);
            if (tid < 0 || tid >= ntex || lv < 0 || lv >= max_levels) {
                sample_err = 1;
                active_mask &= ~(1ULL << i);
                continue;
            }
            int32_t mid = tid * max_levels + lv;
            uint32_t sl = ((uint32_t)mid * 2654435761u) & 127u;
            while (ht_k[sl] != -1 && ht_k[sl] != mid) sl = (sl + 1u) & 127u;
            if (ht_k[sl] == -1) {
                ht_k[sl] = mid;
                ht_v[sl] = (uint8_t)U_mip;
                u_mip_ids[U_mip++] = mid;
            }
            lane_mip_g[i] = ht_v[sl];
        } else {
            lane_mip_g[i] = 0;
        }
    }
    if (active_mask == 0ULL) return;

    // Fetch mip_meta for each unique mip_idx
    if (total_mips <= 512) {
        const auto m = Tensor<int64_t, Position::UB>(OFF_MIP_META);
        for (int32_t g = 0; g < U_mip; ++g) {
            int64_t base = (int64_t)u_mip_ids[g] * 4LL;
            u_th[g]   = (int32_t)m.load(base + 0LL);
            u_tw[g]   = (int32_t)m.load(base + 1LL);
            u_loff[g] = m.load(base + 2LL);
        }
    } else {
        const auto m_tmp = Tensor<int64_t, Position::UB>(OFF_MIP_META_TMP);
        for (int32_t g = 0; g < U_mip; ++g) {
            gm_to_ub_pad(m_tmp[g * 4], mip_meta_gm[(int64_t)u_mip_ids[g] * 4LL], 1, 32, 0, 0);
        }
        PipeBarrier<PIPE_ALL>();
        for (int32_t g = 0; g < U_mip; ++g) {
            u_th[g]   = (int32_t)m_tmp.load(g * 4 + 0);
            u_tw[g]   = (int32_t)m_tmp.load(g * 4 + 1);
            u_loff[g] = m_tmp.load(g * 4 + 2);
        }
    }

    const auto ub_tw_f = ub_f(OFF_TW_F);
    const auto ub_th_f = ub_f(OFF_TH_F);
    for (int32_t i = 0; i < 64; ++i) {
        if ((active_mask >> i) & 1ULL) {
            int32_t g = (int32_t)lane_mip_g[i];
            ub_tw_f.store(i, (float)u_tw[g]);
            ub_th_f.store(i, (float)u_th[g]);
        } else {
            ub_tw_f.store(i, 1.0f);
            ub_th_f.store(i, 1.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();

    // 2. Vectorized UV wrapping & bilinear grid coordinate math across all 64 lanes
    const uint64_t t0 = OFF_SCRATCH + 0 * VEC_B;
    const uint64_t t1 = OFF_SCRATCH + 1 * VEC_B;
    const uint64_t t2 = OFF_SCRATCH + 2 * VEC_B;
    const uint64_t uv_u_safe = OFF_SCRATCH + 3 * VEC_B;
    const uint64_t uv_v_safe = OFF_SCRATCH + 4 * VEC_B;

    // Guard |uv| < 8388608.0f
    v_abs_64(t0, OFF_UV + 0 * VEC_B);
    PipeBarrier<PIPE_V>();
    vcmpvs_lt((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(t0).ptr(), 8388608.0f,
              (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
    v_sel_64(uv_u_safe, MSK_TMP0, OFF_UV + 0 * VEC_B, OFF_ZEROS);

    v_abs_64(t0, OFF_UV + 1 * VEC_B);
    PipeBarrier<PIPE_V>();
    vcmpvs_lt((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(t0).ptr(), 8388608.0f,
              (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
    v_sel_64(uv_v_safe, MSK_TMP0, OFF_UV + 1 * VEC_B, OFF_ZEROS);
    PipeBarrier<PIPE_V>();

    // u = uv - floor(uv)
    ResetMask();
    vconv_f322s32f(ub_i(t0).ptr(), ub_f(uv_u_safe).ptr(), (uint8_t)1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_s322f32(ub_f(t1).ptr(), ub_i(t0).ptr(), (uint8_t)1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    v_sub_64(t2, uv_u_safe, t1);  // u_wrap
    PipeBarrier<PIPE_V>();
    v_mul_64(t2, t2, OFF_TW_F);
    PipeBarrier<PIPE_V>();
    v_adds_64(t2, t2, -0.5f);     // x = u_wrap * tw - 0.5
    PipeBarrier<PIPE_V>();
    vconv_f322s32f(ub_i(OFF_X0_I).ptr(), ub_f(t2).ptr(), (uint8_t)1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_s322f32(ub_f(t1).ptr(), ub_i(OFF_X0_I).ptr(), (uint8_t)1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    v_sub_64(OFF_AX_F, t2, t1);   // ax = x - x0

    // v = uv_v - floor(uv_v)
    ResetMask();
    vconv_f322s32f(ub_i(t0).ptr(), ub_f(uv_v_safe).ptr(), (uint8_t)1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_s322f32(ub_f(t1).ptr(), ub_i(t0).ptr(), (uint8_t)1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    v_sub_64(t2, uv_v_safe, t1);  // v_wrap
    PipeBarrier<PIPE_V>();
    v_mul_64(t2, t2, OFF_TH_F);
    PipeBarrier<PIPE_V>();
    v_adds_64(t2, t2, -0.5f);     // y = v_wrap * th - 0.5
    PipeBarrier<PIPE_V>();
    vconv_f322s32f(ub_i(OFF_Y0_I).ptr(), ub_f(t2).ptr(), (uint8_t)1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_s322f32(ub_f(t1).ptr(), ub_i(OFF_Y0_I).ptr(), (uint8_t)1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    v_sub_64(OFF_AY_F, t2, t1);   // ay = y - y0
    PipeBarrier<PIPE_ALL>();

    // Read integer texel coordinates & wrap modulo (tw, th)
    const auto x0_ub = ub_i(OFF_X0_I);
    const auto y0_ub = ub_i(OFF_Y0_I);
    int32_t lane_xa[64], lane_xb[64], lane_ya[64], lane_yb[64];
    uint8_t g_counts[64];
    uint8_t g_lanes[64][64];
    for (int32_t g = 0; g < U_mip; ++g) g_counts[g] = 0;

    for (int32_t i = 0; i < 64; ++i) {
        if (!((active_mask >> i) & 1ULL)) continue;
        int32_t g = (int32_t)lane_mip_g[i];
        int32_t tw = u_tw[g];
        int32_t th = u_th[g];
        int64_t loff = u_loff[g];
        if (tw <= 0 || tw > 0x7fffffff / 16 || th <= 0 || loff < 0 ||
            loff > atlas_texels || (int64_t)tw * (int64_t)th > atlas_texels - loff) {
            sample_err = 1;
            active_mask &= ~(1ULL << i);
            continue;
        }
        int32_t x0i = x0_ub.load(i);
        int32_t y0i = y0_ub.load(i);
        int32_t xa = ascrip::FloorMod<int32_t>(x0i, tw);
        int32_t xb = ascrip::FloorMod<int32_t>(x0i + 1, tw);
        int32_t ya = ascrip::FloorMod<int32_t>(y0i, th);
        int32_t yb = ascrip::FloorMod<int32_t>(y0i + 1, th);
        lane_xa[i] = xa;
        lane_xb[i] = xb;
        lane_ya[i] = ya;
        lane_yb[i] = yb;
        g_lanes[g][g_counts[g]++] = (uint8_t)i;
    }
    if (active_mask == 0ULL) return;

    // Zero tap buffers for inactive/dropped lanes safety (OFF_TAPS aliases Stage 1 OFF_U_WORK)
    const uint64_t p00_r = OFF_TAPS + 0 * VEC_B, p01_r = OFF_TAPS + 1 * VEC_B;
    const uint64_t p10_r = OFF_TAPS + 2 * VEC_B, p11_r = OFF_TAPS + 3 * VEC_B;
    const uint64_t p00_g = OFF_TAPS + 4 * VEC_B, p01_g = OFF_TAPS + 5 * VEC_B;
    const uint64_t p10_g = OFF_TAPS + 6 * VEC_B, p11_g = OFF_TAPS + 7 * VEC_B;
    const uint64_t p00_b = OFF_TAPS + 8 * VEC_B, p01_b = OFF_TAPS + 9 * VEC_B;
    const uint64_t p10_b = OFF_TAPS + 10 * VEC_B, p11_b = OFF_TAPS + 11 * VEC_B;
    v_dup_64(p00_r, 0.0f); v_dup_64(p01_r, 0.0f); v_dup_64(p10_r, 0.0f); v_dup_64(p11_r, 0.0f);
    if (want_rgb) {
        v_dup_64(p00_g, 0.0f); v_dup_64(p01_g, 0.0f); v_dup_64(p10_g, 0.0f); v_dup_64(p11_g, 0.0f);
        v_dup_64(p00_b, 0.0f); v_dup_64(p01_b, 0.0f); v_dup_64(p10_b, 0.0f); v_dup_64(p11_b, 0.0f);
    }
    PipeBarrier<PIPE_V>();

    // Build processing order: if cached_mip_idx is in u_mip_ids, run it FIRST to prevent eviction!
    int32_t g_order[64];
    int32_t n_order = 0;
    int32_t cached_g = -1;
    for (int32_t g = 0; g < U_mip; ++g) {
        if (g_counts[g] > 0 && u_mip_ids[g] == cached_mip_idx) {
            cached_g = g;
            g_order[n_order++] = g;
            break;
        }
    }
    for (int32_t g = 0; g < U_mip; ++g) {
        if (g_counts[g] > 0 && g != cached_g) {
            g_order[n_order++] = g;
        }
    }

    // Track Tier 3 batched MTE2 bursts across groups
    int32_t t3_burst_slot = 0;
    uint8_t t3_lanes[64];
    int32_t t3_n_lanes = 0;
    int32_t t3_slot00[64], t3_slot01[64], t3_slot10[64], t3_slot11[64];  // in floats inside ub_tex_patch
    const auto ub_patch = ub_f(OFF_TEX_PATCH);
    const auto ub_smip = ub_f(OFF_SMALL_MIP);

    // Track whether a single group covers ALL active lanes via Tier 1 or Tier 2 (enables fast UB vgather!)
    bool single_group_fast = (n_order == 1);

    for (int32_t oi = 0; oi < n_order; ++oi) {
        const int32_t g = g_order[oi];
        const int32_t mid = u_mip_ids[g];
        const int32_t tw = u_tw[g];
        const int32_t th = u_th[g];
        const int64_t loff = u_loff[g];
        const int32_t cnt = (int32_t)g_counts[g];
        const int64_t mip_texels = (int64_t)tw * (int64_t)th;

        // Tier 1: Persistent Small-Mip UB Cache (<= 4096 texels = 64 KB)
        const bool use_tier1 = (mip_texels <= 4096LL) && (mid == cached_mip_idx || mip_texels <= 1024LL || cnt >= 4);
        if (use_tier1) {
            if (mid != cached_mip_idx) {
                gm_to_ub_pad(ub_smip, buf4[loff * 4LL], 1, (int32_t)(mip_texels * 16LL), 0, 0);
                cached_mip_idx = mid;
                PipeBarrier<PIPE_ALL>();
            }
            if (single_group_fast && cnt >= 16) {
                // Fast vectorized UB vgather path
                const auto o00 = ub_u(OFF_TEX_OFF + 0 * VEC_B);
                const auto o01 = ub_u(OFF_TEX_OFF + 1 * VEC_B);
                const auto o10 = ub_u(OFF_TEX_OFF + 2 * VEC_B);
                const auto o11 = ub_u(OFF_TEX_OFF + 3 * VEC_B);
                for (int32_t i = 0; i < 64; ++i) {
                    if ((active_mask >> i) & 1ULL) {
                        o00.store(i, (uint32_t)((lane_ya[i] * tw + lane_xa[i]) * 16));
                        o01.store(i, (uint32_t)((lane_ya[i] * tw + lane_xb[i]) * 16));
                        o10.store(i, (uint32_t)((lane_yb[i] * tw + lane_xa[i]) * 16));
                        o11.store(i, (uint32_t)((lane_yb[i] * tw + lane_xb[i]) * 16));
                    } else {
                        o00.store(i, 0u); o01.store(i, 0u); o10.store(i, 0u); o11.store(i, 0u);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                const uint64_t b = (uint64_t)ub_smip.ptr();
                v_gather_64(p00_r, OFF_TEX_OFF + 0 * VEC_B, b + 0);
                v_gather_64(p01_r, OFF_TEX_OFF + 1 * VEC_B, b + 0);
                v_gather_64(p10_r, OFF_TEX_OFF + 2 * VEC_B, b + 0);
                v_gather_64(p11_r, OFF_TEX_OFF + 3 * VEC_B, b + 0);
                if (want_rgb) {
                    v_gather_64(p00_g, OFF_TEX_OFF + 0 * VEC_B, b + 4);
                    v_gather_64(p01_g, OFF_TEX_OFF + 1 * VEC_B, b + 4);
                    v_gather_64(p10_g, OFF_TEX_OFF + 2 * VEC_B, b + 4);
                    v_gather_64(p11_g, OFF_TEX_OFF + 3 * VEC_B, b + 4);
                    v_gather_64(p00_b, OFF_TEX_OFF + 0 * VEC_B, b + 8);
                    v_gather_64(p01_b, OFF_TEX_OFF + 1 * VEC_B, b + 8);
                    v_gather_64(p10_b, OFF_TEX_OFF + 2 * VEC_B, b + 8);
                    v_gather_64(p11_b, OFF_TEX_OFF + 3 * VEC_B, b + 8);
                }
                PipeBarrier<PIPE_V>();
            } else {
                for (int32_t k = 0; k < cnt; ++k) {
                    const int32_t i = (int32_t)g_lanes[g][k];
                    const int32_t f00 = (lane_ya[i] * tw + lane_xa[i]) * 4;
                    const int32_t f01 = (lane_ya[i] * tw + lane_xb[i]) * 4;
                    const int32_t f10 = (lane_yb[i] * tw + lane_xa[i]) * 4;
                    const int32_t f11 = (lane_yb[i] * tw + lane_xb[i]) * 4;
                    ub_f(p00_r).store(i, ub_smip.load(f00));
                    ub_f(p01_r).store(i, ub_smip.load(f01));
                    ub_f(p10_r).store(i, ub_smip.load(f10));
                    ub_f(p11_r).store(i, ub_smip.load(f11));
                    if (want_rgb) {
                        ub_f(p00_g).store(i, ub_smip.load(f00 + 1));
                        ub_f(p01_g).store(i, ub_smip.load(f01 + 1));
                        ub_f(p10_g).store(i, ub_smip.load(f10 + 1));
                        ub_f(p11_g).store(i, ub_smip.load(f11 + 1));
                        ub_f(p00_b).store(i, ub_smip.load(f00 + 2));
                        ub_f(p01_b).store(i, ub_smip.load(f01 + 2));
                        ub_f(p10_b).store(i, ub_smip.load(f10 + 2));
                        ub_f(p11_b).store(i, ub_smip.load(f11 + 2));
                    }
                }
            }
            continue;
        }

        // Check Tier 2 eligibility: coherent 2D bounding box fitting in ub_tex_patch
        // Only if no prior Tier 3 bursts are already pending in ub_tex_patch!
        bool can_tier2 = (t3_burst_slot == 0);
        int32_t min_x = tw, max_x = -1, min_y = th, max_y = -1;
        if (can_tier2) {
            for (int32_t k = 0; k < cnt; ++k) {
                const int32_t i = (int32_t)g_lanes[g][k];
                if (lane_xa[i] > lane_xb[i] || lane_ya[i] > lane_yb[i]) {
                    can_tier2 = false;
                    break;
                }
                if (lane_xa[i] < min_x) min_x = lane_xa[i];
                if (lane_xb[i] > max_x) max_x = lane_xb[i];
                if (lane_ya[i] < min_y) min_y = lane_ya[i];
                if (lane_yb[i] > max_y) max_y = lane_yb[i];
            }
        }
        int32_t bbox_w = max_x - min_x + 1;
        int32_t bbox_h = max_y - min_y + 1;
        int32_t ub_pitch_tex = (bbox_w + 1) & ~1;  // copy_gm_to_ubuf_align_b32 pads each row of bbox_w*16B to 32B
        if (can_tier2 && bbox_w > 0 && bbox_h > 0 &&
            (int64_t)ub_pitch_tex * (int64_t)bbox_h <= TEX_PATCH_MAX_TEXELS &&
            ((int64_t)ub_pitch_tex * (int64_t)bbox_h <= (int64_t)cnt * 16LL || cnt >= 16)) {
            const int64_t src_off = (loff + (int64_t)min_y * (int64_t)tw + (int64_t)min_x) * 4LL;
            const int32_t src_stride_b = (tw - bbox_w) * 16;
            gm_to_ub_pad(ub_patch, buf4[src_off], bbox_h, bbox_w * 16, src_stride_b, 0);
            PipeBarrier<PIPE_ALL>();
            if (single_group_fast && cnt >= 16) {
                const auto o00 = ub_u(OFF_TEX_OFF + 0 * VEC_B);
                const auto o01 = ub_u(OFF_TEX_OFF + 1 * VEC_B);
                const auto o10 = ub_u(OFF_TEX_OFF + 2 * VEC_B);
                const auto o11 = ub_u(OFF_TEX_OFF + 3 * VEC_B);
                for (int32_t i = 0; i < 64; ++i) {
                    if ((active_mask >> i) & 1ULL) {
                        o00.store(i, (uint32_t)(((lane_ya[i] - min_y) * ub_pitch_tex + (lane_xa[i] - min_x)) * 16));
                        o01.store(i, (uint32_t)(((lane_ya[i] - min_y) * ub_pitch_tex + (lane_xb[i] - min_x)) * 16));
                        o10.store(i, (uint32_t)(((lane_yb[i] - min_y) * ub_pitch_tex + (lane_xa[i] - min_x)) * 16));
                        o11.store(i, (uint32_t)(((lane_yb[i] - min_y) * ub_pitch_tex + (lane_xb[i] - min_x)) * 16));
                    } else {
                        o00.store(i, 0u); o01.store(i, 0u); o10.store(i, 0u); o11.store(i, 0u);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                const uint64_t b = (uint64_t)ub_patch.ptr();
                v_gather_64(p00_r, OFF_TEX_OFF + 0 * VEC_B, b + 0);
                v_gather_64(p01_r, OFF_TEX_OFF + 1 * VEC_B, b + 0);
                v_gather_64(p10_r, OFF_TEX_OFF + 2 * VEC_B, b + 0);
                v_gather_64(p11_r, OFF_TEX_OFF + 3 * VEC_B, b + 0);
                if (want_rgb) {
                    v_gather_64(p00_g, OFF_TEX_OFF + 0 * VEC_B, b + 4);
                    v_gather_64(p01_g, OFF_TEX_OFF + 1 * VEC_B, b + 4);
                    v_gather_64(p10_g, OFF_TEX_OFF + 2 * VEC_B, b + 4);
                    v_gather_64(p11_g, OFF_TEX_OFF + 3 * VEC_B, b + 4);
                    v_gather_64(p00_b, OFF_TEX_OFF + 0 * VEC_B, b + 8);
                    v_gather_64(p01_b, OFF_TEX_OFF + 1 * VEC_B, b + 8);
                    v_gather_64(p10_b, OFF_TEX_OFF + 2 * VEC_B, b + 8);
                    v_gather_64(p11_b, OFF_TEX_OFF + 3 * VEC_B, b + 8);
                }
                PipeBarrier<PIPE_V>();
            } else {
                for (int32_t k = 0; k < cnt; ++k) {
                    const int32_t i = (int32_t)g_lanes[g][k];
                    const int32_t f00 = ((lane_ya[i] - min_y) * ub_pitch_tex + (lane_xa[i] - min_x)) * 4;
                    const int32_t f01 = ((lane_ya[i] - min_y) * ub_pitch_tex + (lane_xb[i] - min_x)) * 4;
                    const int32_t f10 = ((lane_yb[i] - min_y) * ub_pitch_tex + (lane_xa[i] - min_x)) * 4;
                    const int32_t f11 = ((lane_yb[i] - min_y) * ub_pitch_tex + (lane_xb[i] - min_x)) * 4;
                    ub_f(p00_r).store(i, ub_patch.load(f00));
                    ub_f(p01_r).store(i, ub_patch.load(f01));
                    ub_f(p10_r).store(i, ub_patch.load(f10));
                    ub_f(p11_r).store(i, ub_patch.load(f11));
                    if (want_rgb) {
                        ub_f(p00_g).store(i, ub_patch.load(f00 + 1));
                        ub_f(p01_g).store(i, ub_patch.load(f01 + 1));
                        ub_f(p10_g).store(i, ub_patch.load(f10 + 1));
                        ub_f(p11_g).store(i, ub_patch.load(f11 + 1));
                        ub_f(p00_b).store(i, ub_patch.load(f00 + 2));
                        ub_f(p01_b).store(i, ub_patch.load(f01 + 2));
                        ub_f(p10_b).store(i, ub_patch.load(f10 + 2));
                        ub_f(p11_b).store(i, ub_patch.load(f11 + 2));
                    }
                }
            }
            continue;
        }

        // Tier 3: Batched Horizontal-Pair 32B MTE2 Fallback (queued across groups -> 1 barrier)
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t i = (int32_t)g_lanes[g][k];
            const int32_t xa = lane_xa[i], xb = lane_xb[i], ya = lane_ya[i], yb = lane_yb[i];
            const int64_t row0 = loff + (int64_t)ya * (int64_t)tw;
            const int64_t row1 = loff + (int64_t)yb * (int64_t)tw;
            t3_lanes[t3_n_lanes] = (uint8_t)i;
            if (xb == xa + 1) {
                const int32_t s0 = t3_burst_slot * 8;
                const int32_t s1 = (t3_burst_slot + 1) * 8;
                t3_burst_slot += 2;
                gm_to_ub_pad(ub_patch[s0], buf4[(row0 + xa) * 4LL], 1, 32, 0, 0);
                gm_to_ub_pad(ub_patch[s1], buf4[(row1 + xa) * 4LL], 1, 32, 0, 0);
                t3_slot00[t3_n_lanes] = s0;
                t3_slot01[t3_n_lanes] = s0 + 4;
                t3_slot10[t3_n_lanes] = s1;
                t3_slot11[t3_n_lanes] = s1 + 4;
            } else {
                const int32_t s0 = t3_burst_slot * 8;
                const int32_t s1 = (t3_burst_slot + 1) * 8;
                const int32_t s2 = (t3_burst_slot + 2) * 8;
                const int32_t s3 = (t3_burst_slot + 3) * 8;
                t3_burst_slot += 4;
                gm_to_ub_pad(ub_patch[s0], buf4[(row0 + xa) * 4LL], 1, 16, 0, 0);
                gm_to_ub_pad(ub_patch[s1], buf4[(row0 + xb) * 4LL], 1, 16, 0, 0);
                gm_to_ub_pad(ub_patch[s2], buf4[(row1 + xa) * 4LL], 1, 16, 0, 0);
                gm_to_ub_pad(ub_patch[s3], buf4[(row1 + xb) * 4LL], 1, 16, 0, 0);
                t3_slot00[t3_n_lanes] = s0;
                t3_slot01[t3_n_lanes] = s1;
                t3_slot10[t3_n_lanes] = s2;
                t3_slot11[t3_n_lanes] = s3;
            }
            ++t3_n_lanes;
        }
    }

    if (t3_n_lanes > 0) {
        PipeBarrier<PIPE_ALL>();
        for (int32_t idx = 0; idx < t3_n_lanes; ++idx) {
            const int32_t i = (int32_t)t3_lanes[idx];
            const int32_t f00 = t3_slot00[idx], f01 = t3_slot01[idx], f10 = t3_slot10[idx], f11 = t3_slot11[idx];
            ub_f(p00_r).store(i, ub_patch.load(f00));
            ub_f(p01_r).store(i, ub_patch.load(f01));
            ub_f(p10_r).store(i, ub_patch.load(f10));
            ub_f(p11_r).store(i, ub_patch.load(f11));
            if (want_rgb) {
                ub_f(p00_g).store(i, ub_patch.load(f00 + 1));
                ub_f(p01_g).store(i, ub_patch.load(f01 + 1));
                ub_f(p10_g).store(i, ub_patch.load(f10 + 1));
                ub_f(p11_g).store(i, ub_patch.load(f11 + 1));
                ub_f(p00_b).store(i, ub_patch.load(f00 + 2));
                ub_f(p01_b).store(i, ub_patch.load(f01 + 2));
                ub_f(p10_b).store(i, ub_patch.load(f10 + 2));
                ub_f(p11_b).store(i, ub_patch.load(f11 + 2));
            }
        }
    }

    // 3. Vectorized bilinear interpolation across all 64 lanes
    PipeBarrier<PIPE_ALL>();
    const uint64_t one_ax = t0;
    const uint64_t one_ay = t1;
    const uint64_t row0_v = t2;
    const uint64_t row1_v = uv_u_safe;
    const uint64_t tmp_v  = uv_v_safe;
    v_sub_64(one_ax, OFF_ONES, OFF_AX_F);
    v_sub_64(one_ay, OFF_ONES, OFF_AY_F);
    PipeBarrier<PIPE_V>();

    // R channel
    v_mul_64(row0_v, p00_r, one_ax);
    v_mul_64(row1_v, p10_r, one_ax);
    PipeBarrier<PIPE_V>();
    v_mla_64(row0_v, p01_r, OFF_AX_F);
    v_mla_64(row1_v, p11_r, OFF_AX_F);
    PipeBarrier<PIPE_V>();
    v_mul_64(tmp_v, row0_v, one_ay);
    PipeBarrier<PIPE_V>();
    v_mla_64(tmp_v, row1_v, OFF_AY_F);
    PipeBarrier<PIPE_V>();
    v_copy_64(out_r_addr, tmp_v);

    if (want_rgb) {
        // G channel
        v_mul_64(row0_v, p00_g, one_ax);
        v_mul_64(row1_v, p10_g, one_ax);
        PipeBarrier<PIPE_V>();
        v_mla_64(row0_v, p01_g, OFF_AX_F);
        v_mla_64(row1_v, p11_g, OFF_AX_F);
        PipeBarrier<PIPE_V>();
        v_mul_64(tmp_v, row0_v, one_ay);
        PipeBarrier<PIPE_V>();
        v_mla_64(tmp_v, row1_v, OFF_AY_F);
        PipeBarrier<PIPE_V>();
        v_copy_64(out_g_addr, tmp_v);

        // B channel
        v_mul_64(row0_v, p00_b, one_ax);
        v_mul_64(row1_v, p10_b, one_ax);
        PipeBarrier<PIPE_V>();
        v_mla_64(row0_v, p01_b, OFF_AX_F);
        v_mla_64(row1_v, p11_b, OFF_AX_F);
        PipeBarrier<PIPE_V>();
        v_mul_64(tmp_v, row0_v, one_ay);
        PipeBarrier<PIPE_V>();
        v_mla_64(tmp_v, row1_v, OFF_AY_F);
        PipeBarrier<PIPE_V>();
        v_copy_64(out_b_addr, tmp_v);
    }
    PipeBarrier<PIPE_V>();
}

// Return distance and squared distance in scratch vectors 0 and 1.
__aicore__ inline void point_direction_64(int row, uint64_t xwx, uint64_t ldx)
{
    const auto lights_ub = ub_f(OFF_LIGHTS);
    const float lpx = lights_ub.load(row + 4), lpy = lights_ub.load(row + 5), lpz = lights_ub.load(row + 6);
    const uint64_t xwy = xwx + VEC_B, xwz = xwy + VEC_B, ldy = ldx + VEC_B, ldz = ldy + VEC_B;
    constexpr uint64_t s0 = OFF_SCRATCH, s1 = s0 + VEC_B;
    v_muls_64(ldx, xwx, -1.0f); v_muls_64(ldy, xwy, -1.0f); v_muls_64(ldz, xwz, -1.0f);
    PipeBarrier<PIPE_V>();
    v_adds_64(ldx, ldx, lpx); v_adds_64(ldy, ldy, lpy); v_adds_64(ldz, ldz, lpz);
    PipeBarrier<PIPE_V>();
    v_dot3_64(s0, ldx, ldy, ldz, ldx, ldy, ldz);
    PipeBarrier<PIPE_V>();
    v_sqrt_64(s0, s0);
    PipeBarrier<PIPE_V>();
    v_maxs_64(s0, s0, 1e-4f);  // dd
    PipeBarrier<PIPE_V>();
    v_div_64(ldx, ldx, s0);
    v_div_64(ldy, ldy, s0);
    v_div_64(ldz, ldz, s0);
    v_mul_64(s1, s0, s0);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void mujoco_falloff_64(int row, uint64_t ldx, uint64_t att)
{
    const auto lights_ub = ub_f(OFF_LIGHTS);
    const uint64_t ldy = ldx + VEC_B, ldz = ldy + VEC_B;
    constexpr uint64_t s0 = OFF_SCRATCH, s1 = s0 + VEC_B, s2 = s1 + VEC_B, s3 = s2 + VEC_B;
    // att = 1 / (constant + linear * d + quadratic * d^2)
    v_muls_64(s1, s1, lights_ub.load(row + 14));
    v_muls_64(s2, s0, lights_ub.load(row + 13));
    PipeBarrier<PIPE_V>();
    v_add_64(s1, s1, s2);
    PipeBarrier<PIPE_V>();
    v_adds_64(s1, s1, lights_ub.load(row + 12));
    PipeBarrier<PIPE_V>();
    v_maxs_64(s1, s1, 1e-12f);
    PipeBarrier<PIPE_V>();
    v_div_64(att, OFF_ONES, s1);
    const float cutoff = lights_ub.load(row + 11);
    if (cutoff >= 0.0f) {
        // ld points toward the light. Its cone points away.
        v_muls_64(s0, ldx, -lights_ub.load(row + 8));
        v_muls_64(s1, ldy, -lights_ub.load(row + 9));
        v_muls_64(s2, ldz, -lights_ub.load(row + 10));
        PipeBarrier<PIPE_V>();
        v_add_64(s0, s0, s1);
        PipeBarrier<PIPE_V>();
        v_add_64(s0, s0, s2);
        PipeBarrier<PIPE_V>();
        v_dup_64(s3, cutoff);
        PipeBarrier<PIPE_V>();
        vcmpv_le((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(s3).ptr(), ub_f(s0).ptr(),
                 (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0, (uint16_t)0);
        const float exponent = lights_ub.load(row + 7);
        if (exponent > 0.0f) {
            v_clamp_64(s1, s0, 1e-30f, 1.0f);
            PipeBarrier<PIPE_V>();
            v_ln_64(s1, s1);
            PipeBarrier<PIPE_V>();
            v_muls_64(s1, s1, exponent);
            PipeBarrier<PIPE_V>();
            v_exp_64(s1, s1);
            PipeBarrier<PIPE_V>();
            v_mul_64(att, att, s1);
            PipeBarrier<PIPE_V>();
            vcmpvs_gt((__ubuf__ uint8_t*)ub_m(MSK_TMP1).ptr(), ub_f(s0).ptr(), 0.0f,
                      (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
            v_sel_64(att, MSK_TMP1, att, OFF_ZEROS);
        }
        PipeBarrier<PIPE_V>();
        v_sel_64(att, MSK_TMP0, att, OFF_ZEROS);
    }
    PipeBarrier<PIPE_V>();
}

// Stage 1 reuses the 24 geometry vectors after exporting UV gradients to pixel space.
// Shade each distinct triangle in a 64-pixel tile once, then gather back to pixel order.
__aicore__ inline void mujoco_gouraud_64(uint64_t ent, const float eye[3], int32_t count)
{
    constexpr uint64_t x = OFF_U_WORK, n = x + 3 * VEC_B, view = n + 3 * VEC_B;
    constexpr uint64_t ld = view + 3 * VEC_B, half_dir = ld + 3 * VEC_B;
    constexpr uint64_t base = half_dir + 3 * VEC_B, lit = base + 3 * VEC_B;
    constexpr uint64_t shin = lit + 3 * VEC_B, spec = shin + VEC_B, att = spec + VEC_B;
    constexpr uint64_t s = OFF_SCRATCH, p = s + 4 * VEC_B, cn = p + 3 * VEC_B;
    constexpr uint64_t ndl = cn + 3 * VEC_B, highlight = ndl + VEC_B;
    const auto lights = ub_f(OFF_LIGHTS);

    v_gather_64(shin, OFF_U_SEQ96, OFF_MATF_U + 18 * 4);
    v_gather_64(spec, OFF_U_SEQ96, OFF_MATF_U + 20 * 4);
    for (int j = 0; j < 3; ++j) {
        v_gather_64(base + j * VEC_B, OFF_U_SEQ96, OFF_MATF_U + j * 4);
        v_dup_64(OFF_NW + j * VEC_B, 0.0f);
    }
    PipeBarrier<PIPE_V>();
    v_muls_64(shin, shin, 128.0f);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            v_gather_64(p + j * VEC_B, OFF_U_SEQ96, OFF_VTRI_U + i * 32 + j * 4);
            v_gather_64(cn + j * VEC_B, OFF_U_SEQ96, OFF_MATF_U + (9 + i * 3 + j) * 4);
            v_gather_64(lit + j * VEC_B, OFF_U_SEQ96, OFF_MATF_U + (21 + j) * 4);
        }
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < 3; ++j) {
            const uint64_t b = j * VEC_B;
            for (int k = 0; k < 3; ++k)
                v_gather_64(s + k * VEC_B, OFF_U_SEQ_ENT, ent + (12 + j * 3 + k) * 4);
            v_gather_64(s + 3 * VEC_B, OFF_U_SEQ_ENT, ent + (21 + j) * 4);
            v_axpy_64(lit + b, base + b, ub_f(OFF_AMBIENT).load(j));
            PipeBarrier<PIPE_V>();
            v_dot3_64(x + b, p, p + VEC_B, p + 2 * VEC_B, s, s + VEC_B, s + 2 * VEC_B);
            v_dot3_64(n + b, cn, cn + VEC_B, cn + 2 * VEC_B, s, s + VEC_B, s + 2 * VEC_B);
            PipeBarrier<PIPE_V>();
            v_add_64(x + b, x + b, s + 3 * VEC_B);
            v_dup_64(view + b, eye[j]);
            PipeBarrier<PIPE_V>();
            v_sub_64(view + b, view + b, x + b);
        }
        PipeBarrier<PIPE_V>();
        v_norm3_64(n, n + VEC_B, n + 2 * VEC_B, s);
        PipeBarrier<PIPE_V>();
        v_norm3_64(view, view + VEC_B, view + 2 * VEC_B, s);
        PipeBarrier<PIPE_V>();
        for (int li = 0; li < count; ++li) {
            const int row = li * 24;
            if (lights.load(row + 3) == 0.0f) {
                for (int j = 0; j < 3; ++j) v_dup_64(ld + j * VEC_B, lights.load(row + 4 + j));
                v_dup_64(att, 1.0f);
            } else {
                point_direction_64(row, x, ld);
                mujoco_falloff_64(row, ld, att);
            }
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < 3; ++j)
                v_add_64(half_dir + j * VEC_B, ld + j * VEC_B, view + j * VEC_B);
            PipeBarrier<PIPE_V>();
            v_norm3_64(half_dir, half_dir + VEC_B, half_dir + 2 * VEC_B, s);
            v_dot3_64(ndl, n, n + VEC_B, n + 2 * VEC_B, ld, ld + VEC_B, ld + 2 * VEC_B);
            PipeBarrier<PIPE_V>();
            v_dot3_64(highlight, n, n + VEC_B, n + 2 * VEC_B, half_dir, half_dir + VEC_B, half_dir + 2 * VEC_B);
            v_maxs_64(ndl, ndl, 0.0f);
            PipeBarrier<PIPE_V>();
            vcmpvs_gt((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(ndl).ptr(), 0.0f,
                      (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
            v_clamp_64(highlight, highlight, 1e-30f, 1.0f);
            PipeBarrier<PIPE_V>();
            v_ln_64(highlight, highlight);
            PipeBarrier<PIPE_V>();
            v_mul_64(highlight, highlight, shin);
            PipeBarrier<PIPE_V>();
            v_exp_64(highlight, highlight);
            PipeBarrier<PIPE_V>();
            v_sel_64(highlight, MSK_TMP0, highlight, OFF_ZEROS);
            PipeBarrier<PIPE_V>();
            v_mul_64(highlight, highlight, spec);
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < 3; ++j) {
                const uint64_t b = j * VEC_B;
                v_muls_64(s, ndl, lights.load(row + j));
                v_muls_64(s + VEC_B, highlight, lights.load(row + 20 + j));
                PipeBarrier<PIPE_V>();
                v_adds_64(s, s, lights.load(row + 16 + j));
                PipeBarrier<PIPE_V>();
                v_mla_64(s + VEC_B, s, base + b);
                PipeBarrier<PIPE_V>();
                v_mla_64(lit + b, s + VEC_B, att);
                PipeBarrier<PIPE_V>();
            }
        }
        for (int j = 0; j < 3; ++j) {
            const uint64_t b = j * VEC_B;
            v_clamp_64(lit + b, lit + b, 0.0f, 1.0f);
            PipeBarrier<PIPE_V>();
            v_gather_64(s, OFF_U_OFF4, lit + b);
            PipeBarrier<PIPE_V>();
            v_mla_64(OFF_NW + b, s, OFF_C + i * VEC_B);
            PipeBarrier<PIPE_V>();
        }
    }
    v_add_64(s, OFF_C, OFF_C + VEC_B);
    PipeBarrier<PIPE_V>();
    v_add_64(s, s, OFF_C + 2 * VEC_B);
    PipeBarrier<PIPE_V>();
    for (int j = 0; j < 3; ++j)
        v_div_64(OFF_NW + j * VEC_B, OFF_NW + j * VEC_B, s);
    PipeBarrier<PIPE_V>();
}

}  // namespace sapien_pbr

// ============================================================================================
// Main Kernel Entry
// ============================================================================================
__aicore__ inline void sapien_batch_pbr_shade_vec(
    GM_ADDR triangles_, GM_ADDR depth_in_, GM_ADDR v4_, GM_ADDR mat_f_, GM_ADDR tri_meta_,
    GM_ADDR te_, GM_ADDR buf4_, GM_ADDR mip_meta_, GM_ADDR poses_, GM_ADDR world_from_camera_,
    GM_ADDR cameras_, GM_ADDR lights_, GM_ADDR ambient_, GM_ADDR shadow_map_, GM_ADDR light_vp_,
    GM_ADDR rgb_, GM_ADDR depth_out_, GM_ADDR shade_status_, GM_ADDR sample_status_,
    int32_t pixels, int32_t width, int32_t height, int32_t pixel_pitch, int32_t blocks,
    int32_t vertex_count, int32_t triangle_count, int32_t entity_count, int32_t ntex, int32_t max_levels,
    int64_t atlas_texels, int32_t rgb_pitch, int32_t views, int32_t num_lights, int32_t feature_flags,
    int32_t shadow_size, int32_t shadow_light_idx, float shadow_bias, float shadow_strength, GM_ADDR workspace)
{
    using namespace sapien_pbr;
    (void)height;
    (void)vertex_count;
    (void)workspace;

    GMTensor<int32_t> triangles((__gm__ int32_t*)triangles_);
    GMTensor<int64_t> depth_in((__gm__ int64_t*)depth_in_);
    GMTensor<float> v4((__gm__ float*)v4_);
    GMTensor<float> mat_f((__gm__ float*)mat_f_);
    GMTensor<int32_t> tri_meta((__gm__ int32_t*)tri_meta_);
    GMTensor<int32_t> te((__gm__ int32_t*)te_);
    GMTensor<float> buf4((__gm__ float*)buf4_);
    GMTensor<int64_t> mip_meta((__gm__ int64_t*)mip_meta_);
    GMTensor<float> poses((__gm__ float*)poses_);
    GMTensor<float> world_from_camera((__gm__ float*)world_from_camera_);
    GMTensor<float> cameras((__gm__ float*)cameras_);
    GMTensor<float> lights((__gm__ float*)lights_);
    GMTensor<float> ambient((__gm__ float*)ambient_);
    GMTensor<float> shadow_map((__gm__ float*)shadow_map_);
    GMTensor<float> light_vp((__gm__ float*)light_vp_);

    GMTensor<uint8_t> rgb((__gm__ uint8_t*)rgb_);
    GMTensor<float> depth_out((__gm__ float*)depth_out_);
    GMTensor<int32_t> shade_status((__gm__ int32_t*)shade_status_);
    GMTensor<int32_t> sample_status((__gm__ int32_t*)sample_status_);

    SetAtomicNone();
    ResetMask();
    SetMaskNorm();

    if (pixels <= 0 || views <= 0 || blocks <= 0 || width <= 0) {
        return;
    }

    const int32_t core = GetVecIdx();
    const int32_t vec_count = GetVecNum();

    // ----------------------------------------------------------------------------------------
    // Core-level constant UB initialization (once per launch)
    // ----------------------------------------------------------------------------------------
    const auto ub_interleave = ub_u(OFF_INTERLEAVE);
    const auto ub_even_u32 = ub_u(OFF_EVEN_U32);
    for (int32_t lane = 0; lane < 64; ++lane) {
        const uint32_t m4 = (uint32_t)(lane * 4);
        const int32_t m3 = lane * 3;
        ub_interleave.store(m3 + 0, m4);
        ub_interleave.store(m3 + 1, m4 + 256u);
        ub_interleave.store(m3 + 2, m4 + 512u);
        ub_even_u32.store(lane, (uint32_t)(lane * 8));
    }
    v_dup_64(OFF_ZEROS, 0.0f);
    v_dup_64(OFF_ONES, 1.0f);
    v_dup_64(OFF_THIRDS, 1.0f / 3.0f);
    for (int32_t ms = 0; ms < 8; ++ms) {
        set_mask_u64(ms, 0ULL);
    }

    const int32_t total_mips = ntex * max_levels;
    if (ntex > 0 && total_mips <= 512) {
        gm_to_ub_pad(Tensor<int64_t, Position::UB>(OFF_MIP_META), mip_meta, 1, total_mips * 32, 0, 0);
    }
    const int32_t n_lights = (num_lights > 16) ? 16 : ((num_lights < 0) ? 0 : num_lights);
    // Flag 32 adds the MuJoCo cone, distance coefficients and local ambient.
    const int32_t light_stride = (feature_flags & 32) ? 24 : 8;
    if (n_lights > 0) {
        gm_to_ub_pad(ub_f(OFF_LIGHTS), lights, 1, n_lights * light_stride * 4, 0, 0);
    }
    gm_to_ub_pad(ub_f(OFF_AMBIENT), ambient, 1, 16, 0, 0);

    bool shadows_active = (shadow_size >= 3 && shadow_light_idx >= 0 && shadow_light_idx < n_lights);
    if (shadows_active) {
        gm_to_ub_pad(ub_f(OFF_LVP), light_vp, 1, 64, 0, 0);
    }
    PipeBarrier<PIPE_ALL>();

    const float amb_r = ub_f(OFF_AMBIENT).load(0);
    const float amb_g = ub_f(OFF_AMBIENT).load(1);
    const float amb_b = ub_f(OFF_AMBIENT).load(2);
    float s_lp_x = 0.0f, s_lp_y = 0.0f, s_lp_z = 0.0f;
    if (shadows_active) {
        const float skind = ub_f(OFF_LIGHTS).load(shadow_light_idx * light_stride + 3);
        if (skind != 0.0f) {
            shadows_active = false;
        } else {
            s_lp_x = ub_f(OFF_LIGHTS).load(shadow_light_idx * light_stride + 4);
            s_lp_y = ub_f(OFF_LIGHTS).load(shadow_light_idx * light_stride + 5);
            s_lp_z = ub_f(OFF_LIGHTS).load(shadow_light_idx * light_stride + 6);
        }
    }

    // Persistent texture & shadow caches across tiles on this core
    int32_t cached_mip_idx = -1;
    int32_t sh_x0 = 0, sh_y0 = 0, sh_w = 0, sh_h = 0, sh_pitch = 0;

    // Assign views & tile workers
    const bool multi_view_loop = (views > vec_count);
    const int32_t v_start = multi_view_loop ? core : ascrip::FloorMod<int32_t>(core, views);
    const int32_t v_step = multi_view_loop ? vec_count : views;
    const int32_t v_limit = multi_view_loop ? views : (v_start + 1);

    for (int64_t view = v_start; view < v_limit; view += v_step) {
        const int32_t start_group = multi_view_loop ? 0 : (core / views);
        const int32_t stride_group = multi_view_loop ? 1 : ((vec_count + views - 1 - view) / views);
        if (stride_group <= 0) continue;

        // Per-view camera & Twc load
        gm_to_ub_pad(ub_f(OFF_CAM), cameras[view * 8], 1, 32, 0, 0);
        gm_to_ub_pad(ub_f(OFF_TWC), world_from_camera[view * 16], 1, 64, 0, 0);
        PipeBarrier<PIPE_ALL>();

        const float cam_fx = ub_f(OFF_CAM).load(0);
        const float cam_fy = ub_f(OFF_CAM).load(1);
        const float cam_cx = ub_f(OFF_CAM).load(2);
        const float cam_cy = ub_f(OFF_CAM).load(3);
        const float inv_fx = 1.0f / cam_fx;
        const float inv_fy = 1.0f / cam_fy;

        float Rwc[3][3];
        float cam_p[3];
        for (int32_t r = 0; r < 3; ++r) {
            Rwc[r][0] = ub_f(OFF_TWC).load(r * 4 + 0);
            Rwc[r][1] = ub_f(OFF_TWC).load(r * 4 + 1);
            Rwc[r][2] = ub_f(OFF_TWC).load(r * 4 + 2);
            cam_p[r]  = ub_f(OFF_TWC).load(r * 4 + 3);
        }

        // Precompute up to 256 entity transforms into persistent UB cache
        const int32_t cache_ents = (entity_count > 256) ? 256 : entity_count;
        if (cache_ents == 0) {
            const auto empty_pose = ub_f(OFF_ENT_CACHE);
            for (int32_t i = 0; i < 24; ++i) empty_pose.store(i, 0.0f);
            PipeBarrier<PIPE_ALL>();
        } else if (triangle_count > 0) {
            for (int32_t e0 = 0; e0 < cache_ents; e0 += 32) {
                const int32_t ecnt = Min(32, cache_ents - e0);
                gm_to_ub_pad(ub_f(OFF_POSE_INIT), poses[e0 * 16], 1, ecnt * 64, 0, 0);
                PipeBarrier<PIPE_ALL>();
                __ubuf__ float* p_in = ub_f(OFF_POSE_INIT).ptr();
                __ubuf__ float* p_out = ub_f(OFF_ENT_CACHE).ptr() + e0 * 24;
                for (int32_t k = 0; k < ecnt; ++k) {
                    compute_ent_xform(p_out + k * 24, p_in + k * 16, Rwc, cam_p);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }

        // ------------------------------------------------------------------------------------
        // Tile Loop (64 pixels per tile)
        // ------------------------------------------------------------------------------------
        const int32_t active_blocks = (int32_t)(((int64_t)pixels + 63) / 64);
        if (blocks > active_blocks) {
            const auto empty_status = ub_i(OFF_SCRATCH);
            for (int32_t i = 0; i < 8; ++i) empty_status.store(i, 0);
            PipeBarrier<PIPE_ALL>();
            const int64_t extra = (int64_t)active_blocks + start_group;
            for (int64_t group = extra; group < blocks; group += stride_group) {
                const int64_t offset = (view * blocks + group) * 8;
                ub_to_gm_pad(shade_status[offset], empty_status, 1, 32, 0, 0);
                ub_to_gm_pad(sample_status[offset], empty_status, 1, 32, 0, 0);
            }
            PipeBarrier<PIPE_ALL>();
        }
        for (int32_t group = start_group; group < active_blocks; group += stride_group) {
            const int32_t first = (int32_t)(group * 64);
            const int32_t valid = Min(64, pixels - first);

            gm_to_ub_pad(ub_i(OFF_IDS), triangles[view * pixel_pitch + first], 1, valid * 4, 0, 0);
            gm_to_ub_pad(Tensor<int64_t, Position::UB>(OFF_Z64), depth_in[view * pixel_pitch + first], 1, valid * 8, 0, 0);
            PipeBarrier<PIPE_ALL>();

            // Scan hits & deduplicate unique triangles (O(1) hash table)
            uint64_t hit_bits = 0ULL;
            int32_t shade_err = 0;
            int32_t sample_err = 0;
            int32_t U = 0;
            int32_t unique_tids[64];
            uint8_t lane_u[64];
            int32_t ht_key[128];
            uint8_t ht_val[128];
            for (int32_t h = 0; h < 128; ++h) ht_key[h] = -1;

            const auto ids_ub = ub_i(OFF_IDS);
            for (int32_t i = 0; i < valid; ++i) {
                const int32_t tid = ids_ub.load(i);
                if (tid >= 0 && tid < triangle_count) {
                    hit_bits |= (1ULL << i);
                    uint32_t sl = ((uint32_t)tid * 2654435761u) & 127u;
                    while (ht_key[sl] != -1 && ht_key[sl] != tid) sl = (sl + 1u) & 127u;
                    if (ht_key[sl] == -1) {
                        ht_key[sl] = tid;
                        ht_val[sl] = (uint8_t)U;
                        unique_tids[U++] = tid;
                    }
                    lane_u[i] = ht_val[sl];
                } else {
                    if (tid != 2147483647 && tid != -1) shade_err = 1;
                    lane_u[i] = 0;
                }
            }
            for (int32_t i = valid; i < 64; ++i) lane_u[i] = 0;

            // Early-out for all-miss tile
            if (hit_bits == 0ULL) {
                const uint64_t packed_addr = OFF_SCRATCH + 0 * VEC_B;
                const uint64_t depth_addr  = OFF_SCRATCH + 1 * VEC_B;
                const uint64_t flags_addr  = OFF_SCRATCH + 2 * VEC_B;
                const uint64_t sflags_addr = OFF_SCRATCH + 3 * VEC_B;
                v_dup_i32_64(packed_addr, 0);
                v_dup_64(depth_addr, 0.0f);
                const auto fl = ub_i(flags_addr);
                const auto sfl = ub_i(sflags_addr);
                fl.store(0, shade_err);
                for (int32_t k = 1; k < 8; ++k) fl.store(k, 0);
                for (int32_t k = 0; k < 8; ++k) sfl.store(k, 0);
                PipeBarrier<PIPE_ALL>();
                ub_to_gm_pad(rgb[view * rgb_pitch + first * 3], Tensor<uint8_t, Position::UB>(packed_addr), 1, valid * 3, 0, 0);
                ub_to_gm_pad(depth_out[view * pixel_pitch + first], ub_f(depth_addr), 1, valid * 4, 0, 0);
                ub_to_gm_pad(shade_status[view * blocks * 8 + group * 8], fl, 1, 32, 0, 0);
                ub_to_gm_pad(sample_status[view * blocks * 8 + group * 8], sfl, 1, 32, 0, 0);
                PipeBarrier<PIPE_ALL>();
                continue;
            }

            // Extract FP32 zbuf from low 32 bits of int64 depth_in
            v_gather_64(OFF_ZBUF, OFF_EVEN_U32, OFF_Z64);

            // Compute pixel (rx, ry), lane offsets, and hit bitmask
            const auto rx_ub = ub_f(OFF_RX);
            const auto ry_ub = ub_f(OFF_RY);
            const auto u96_ub = ub_u(OFF_U_OFF96);
            const auto u32_ub = ub_u(OFF_U_OFF32);
            const auto u4_ub  = ub_u(OFF_U_OFF4);
            int32_t cy_i = first / width;
            int32_t cx_i = first - cy_i * width;
            for (int32_t i = 0; i < valid; ++i) {
                rx_ub.store(i, ((float)cx_i + 0.5f - cam_cx) * inv_fx);
                ry_ub.store(i, ((float)cy_i + 0.5f - cam_cy) * inv_fy);
                if (++cx_i == width) { cx_i = 0; ++cy_i; }
                const uint32_t u = (uint32_t)lane_u[i];
                u96_ub.store(i, u * 96u);
                u32_ub.store(i, u * 32u);
                u4_ub.store(i, u * 4u);
            }
            for (int32_t i = valid; i < 64; ++i) {
                rx_ub.store(i, 0.0f);
                ry_ub.store(i, 0.0f);
                u96_ub.store(i, 0u);
                u32_ub.store(i, 0u);
                u4_ub.store(i, 0u);
            }
            set_mask_u64(MSK_HIT, hit_bits);

            // Burst-load U unique triangles' tri_meta (32B), mat_f (96B), te (4B)
            const auto tmeta_u = ub_i(OFF_TMETA_U);
            const auto matf_u  = ub_f(OFF_MATF_U);
            const auto te_u    = ub_i(OFF_TE_U);
            const auto vtri_u  = ub_f(OFF_VTRI_U);
            const auto pose_st = ub_f(OFF_POSE_STAGE);
            const auto seq96_ub = ub_u(OFF_U_SEQ96);
            const auto seq32_ub = ub_u(OFF_U_SEQ32);
            const auto seqent_ub = ub_u(OFF_U_SEQ_ENT);

            for (int32_t u = 0; u < U; ++u) {
                const int32_t tid = unique_tids[u];
                gm_to_ub_pad(tmeta_u[u * 8], tri_meta[(int64_t)tid * 8LL], 1, 32, 0, 0);
                gm_to_ub_pad(matf_u[u * 24], mat_f[(int64_t)tid * 24LL], 1, 96, 0, 0);
                if (feature_flags & 16) {
                    gm_to_ub_pad(te_u[u * 8], te[(int64_t)tid], 1, 4, 0, 0);
                }
                seq96_ub.store(u, (uint32_t)(u * 96));
                seq32_ub.store(u, (uint32_t)(u * 32));
            }
            for (int32_t u = U; u < 64; ++u) {
                seq96_ub.store(u, 0u);
                seq32_ub.store(u, 0u);
            }
            PipeBarrier<PIPE_ALL>();

            // Scan unique triangles for tile-level feature flags & burst-load V4 vertices
            bool any_tb = false, any_tr = false, any_tm = false, any_tn = false, any_te = false;
            bool has_large_ent = false;
            for (int32_t u = 0; u < U; ++u) {
                const int32_t f0 = tmeta_u.load(u * 8 + 0);
                const int32_t f1 = tmeta_u.load(u * 8 + 1);
                const int32_t f2 = tmeta_u.load(u * 8 + 2);
                const int32_t tobj = tmeta_u.load(u * 8 + 3);
                const int32_t tb = tmeta_u.load(u * 8 + 4);
                const int32_t tr = tmeta_u.load(u * 8 + 5);
                const int32_t tm = tmeta_u.load(u * 8 + 6);
                const int32_t tn = tmeta_u.load(u * 8 + 7);
                const int32_t tev = (feature_flags & 16) ? te_u.load(u * 8) : -1;

                if (tb >= 0) any_tb = true;
                if (tr >= 0) any_tr = true;
                if (tm >= 0) any_tm = true;
                if (tn >= 0) any_tn = true;
                if (tev >= 0) any_te = true;

                if (f0 < 0 || f0 >= vertex_count || f1 < 0 || f1 >= vertex_count || f2 < 0 || f2 >= vertex_count) {
                    shade_err = 1;
                }
                if (vertex_count > 0) {
                    const int32_t sf0 = (f0 >= 0 && f0 < vertex_count) ? f0 : 0;
                    const int32_t sf1 = (f1 >= 0 && f1 < vertex_count) ? f1 : 0;
                    const int32_t sf2 = (f2 >= 0 && f2 < vertex_count) ? f2 : 0;
                    gm_to_ub_pad(vtri_u[u * 24 + 0],  v4[(int64_t)sf0 * 4LL], 1, 16, 0, 0);
                    gm_to_ub_pad(vtri_u[u * 24 + 8],  v4[(int64_t)sf1 * 4LL], 1, 16, 0, 0);
                    gm_to_ub_pad(vtri_u[u * 24 + 16], v4[(int64_t)sf2 * 4LL], 1, 16, 0, 0);
                } else {
                    for (int32_t j = 0; j < 24; ++j) vtri_u.store(u * 24 + j, 0.0f);
                }

                if (entity_count > 0 && tobj >= 256 && tobj < entity_count) {
                    has_large_ent = true;
                    gm_to_ub_pad(pose_st[u * 16], poses[(int64_t)tobj * 16LL], 1, 64, 0, 0);
                } else {
                    const int32_t safe_o = (tobj >= 0 && tobj < entity_count && tobj < 256) ? tobj : 0;
                    if (tobj < 0 || tobj >= entity_count) shade_err = 1;
                    seqent_ub.store(u, (uint32_t)(safe_o * 96));
                }
            }
            for (int32_t u = U; u < 64; ++u) seqent_ub.store(u, 0u);

            if (ntex <= 0) {
                any_tb = any_tr = any_tm = any_tn = any_te = false;
            } else {
                if (!(feature_flags & 1))  any_tb = false;
                if (!(feature_flags & 2))  any_tr = false;
                if (!(feature_flags & 4))  any_tm = false;
                if (!(feature_flags & 8))  any_tn = false;
                if (!(feature_flags & 16)) any_te = false;
            }
            PipeBarrier<PIPE_ALL>();

            // If any entity index >= 256, build unified OFF_ENT_U table
            uint64_t ent_base_addr = OFF_ENT_CACHE;
            if (has_large_ent) {
                ent_base_addr = OFF_ENT_U;
                __ubuf__ const float* cache_ptr = ub_f(OFF_ENT_CACHE).ptr();
                __ubuf__ const float* st_ptr = ub_f(OFF_POSE_STAGE).ptr();
                __ubuf__ float* eu_ptr = ub_f(OFF_ENT_U).ptr();
                for (int32_t u = 0; u < U; ++u) {
                    const int32_t tobj = tmeta_u.load(u * 8 + 3);
                    if (tobj >= 256 && tobj < entity_count) {
                        compute_ent_xform(eu_ptr + u * 24, st_ptr + u * 16, Rwc, cam_p);
                    } else {
                        const int32_t so = (tobj >= 0 && tobj < cache_ents) ? tobj : 0;
                        if (tobj < 0 || tobj >= entity_count) shade_err = 1;
                        for (int32_t k = 0; k < 24; ++k) eu_ptr[u * 24 + k] = cache_ptr[so * 24 + k];
                    }
                    seqent_ub.store(u, (uint32_t)(u * 96));
                }
                PipeBarrier<PIPE_ALL>();
            }

            // --------------------------------------------------------------------------------
            // Stage 1a: Unpack scalar material fields + compute u-space triangle geometry
            // --------------------------------------------------------------------------------
            // Pixel material fields from matf_u / tmeta_u / te_u
            v_gather_64(OFF_ALB + 0 * VEC_B, OFF_U_OFF96, OFF_MATF_U + 0);
            v_gather_64(OFF_ALB + 1 * VEC_B, OFF_U_OFF96, OFF_MATF_U + 4);
            v_gather_64(OFF_ALB + 2 * VEC_B, OFF_U_OFF96, OFF_MATF_U + 8);
            v_gather_64(OFF_ROUGH,           OFF_U_OFF96, OFF_MATF_U + 18 * 4);
            v_gather_64(OFF_METAL,           OFF_U_OFF96, OFF_MATF_U + 19 * 4);
            v_gather_64(OFF_SPEC,            OFF_U_OFF96, OFF_MATF_U + 20 * 4);
            v_gather_64(OFF_EMIS + 0 * VEC_B, OFF_U_OFF96, OFF_MATF_U + 21 * 4);
            v_gather_64(OFF_EMIS + 1 * VEC_B, OFF_U_OFF96, OFF_MATF_U + 22 * 4);
            v_gather_64(OFF_EMIS + 2 * VEC_B, OFF_U_OFF96, OFF_MATF_U + 23 * 4);

            if (any_tb) v_gather_64(OFF_TB, OFF_U_OFF32, OFF_TMETA_U + 4 * 4);
            if (any_tr) v_gather_64(OFF_TR, OFF_U_OFF32, OFF_TMETA_U + 5 * 4);
            if (any_tm) v_gather_64(OFF_TM, OFF_U_OFF32, OFF_TMETA_U + 6 * 4);
            if (any_tn) v_gather_64(OFF_TN, OFF_U_OFF32, OFF_TMETA_U + 7 * 4);
            if (any_te) v_gather_64(OFF_TE, OFF_U_OFF32, OFF_TE_U);

            // U-space geometry: compute V_cam, e0, e1, u1, u2, nrm, npa
            // Allocation in OFF_U_WORK (24 vectors available)
            const uint64_t uv0x = OFF_U_WORK + 0 * VEC_B, uv0y = OFF_U_WORK + 1 * VEC_B, uv0z = OFF_U_WORK + 2 * VEC_B;
            const uint64_t uv1x = OFF_U_WORK + 3 * VEC_B, uv1y = OFF_U_WORK + 4 * VEC_B, uv1z = OFF_U_WORK + 5 * VEC_B;
            const uint64_t uv2x = OFF_U_WORK + 6 * VEC_B, uv2y = OFF_U_WORK + 7 * VEC_B, uv2z = OFF_U_WORK + 8 * VEC_B;
            const uint64_t ur0  = OFF_U_WORK + 9 * VEC_B, ur1  = OFF_U_WORK + 10 * VEC_B, ur2  = OFF_U_WORK + 11 * VEC_B;
            const uint64_t upa_x = OFF_U_WORK + 12 * VEC_B, upa_y = OFF_U_WORK + 13 * VEC_B, upa_z = OFF_U_WORK + 14 * VEC_B;
            const uint64_t uu1_x = OFF_U_WORK + 15 * VEC_B, uu1_y = OFF_U_WORK + 16 * VEC_B, uu1_z = OFF_U_WORK + 17 * VEC_B;
            const uint64_t uu2_x = OFF_U_WORK + 18 * VEC_B, uu2_y = OFF_U_WORK + 19 * VEC_B, uu2_z = OFF_U_WORK + 20 * VEC_B;
            const uint64_t unrm_x = OFF_U_WORK + 21 * VEC_B, unrm_y = OFF_U_WORK + 22 * VEC_B, unrm_z = OFF_U_WORK + 23 * VEC_B;

            // Gather V0, V1, V2 in u-space
            v_gather_64(uv0x, OFF_U_SEQ96, OFF_VTRI_U + 0);
            v_gather_64(uv0y, OFF_U_SEQ96, OFF_VTRI_U + 4);
            v_gather_64(uv0z, OFF_U_SEQ96, OFF_VTRI_U + 8);
            v_gather_64(uv1x, OFF_U_SEQ96, OFF_VTRI_U + 32);
            v_gather_64(uv1y, OFF_U_SEQ96, OFF_VTRI_U + 36);
            v_gather_64(uv1z, OFF_U_SEQ96, OFF_VTRI_U + 40);
            v_gather_64(uv2x, OFF_U_SEQ96, OFF_VTRI_U + 64);
            v_gather_64(uv2y, OFF_U_SEQ96, OFF_VTRI_U + 68);
            v_gather_64(uv2z, OFF_U_SEQ96, OFF_VTRI_U + 72);
            PipeBarrier<PIPE_V>();

            // Transform V_tri -> V_cam (col by col, reusing ur0..ur2 for R_ec_T cols + t_ec!)
            const uint64_t utmp0 = OFF_SCRATCH + 0 * VEC_B, utmp1 = OFF_SCRATCH + 1 * VEC_B, utmp2 = OFF_SCRATCH + 2 * VEC_B;
            const uint64_t u_d00 = OFF_SCRATCH + 3 * VEC_B, u_d01 = OFF_SCRATCH + 4 * VEC_B, u_d11 = OFF_SCRATCH + 5 * VEC_B;
            const uint64_t u_inv_den = OFF_SCRATCH + 6 * VEC_B, u_npa = OFF_SCRATCH + 7 * VEC_B;
            const uint64_t ue0_x = OFF_SCRATCH + 8 * VEC_B, ue0_y = OFF_SCRATCH + 9 * VEC_B;
            const uint64_t ue1_x = OFF_SCRATCH + 10 * VEC_B, ue1_y = OFF_SCRATCH + 11 * VEC_B;

            // V_cam col c (c = 0..2): upa_{x,y,z}, upb -> e0 (store in uv1), upc -> e1 (store in uv2)
            for (int32_t c = 0; c < 3; ++c) {
                v_gather_64(ur0, OFF_U_SEQ_ENT, ent_base_addr + (0 * 3 + c) * 4);
                v_gather_64(ur1, OFF_U_SEQ_ENT, ent_base_addr + (1 * 3 + c) * 4);
                v_gather_64(ur2, OFF_U_SEQ_ENT, ent_base_addr + (2 * 3 + c) * 4);
                v_gather_64(utmp0, OFF_U_SEQ_ENT, ent_base_addr + (9 + c) * 4);
                PipeBarrier<PIPE_V>();

                const uint64_t dst_pa = (c == 0) ? upa_x : ((c == 1) ? upa_y : upa_z);
                const uint64_t dst_pb = (c == 0) ? unrm_x : ((c == 1) ? unrm_y : unrm_z);
                const uint64_t dst_pc = (c == 0) ? uu1_x : ((c == 1) ? uu1_y : uu1_z);

                v_copy_64(dst_pa, utmp0);
                v_copy_64(dst_pb, utmp0);
                v_copy_64(dst_pc, utmp0);
                PipeBarrier<PIPE_V>();

                v_mla_64(dst_pa, uv0x, ur0);
                v_mla_64(dst_pb, uv1x, ur0);
                v_mla_64(dst_pc, uv2x, ur0);
                PipeBarrier<PIPE_V>();

                v_mla_64(dst_pa, uv0y, ur1);
                v_mla_64(dst_pb, uv1y, ur1);
                v_mla_64(dst_pc, uv2y, ur1);
                PipeBarrier<PIPE_V>();

                v_mla_64(dst_pa, uv0z, ur2);
                v_mla_64(dst_pb, uv1z, ur2);
                v_mla_64(dst_pc, uv2z, ur2);
                PipeBarrier<PIPE_V>();
            }
            // Note: now upa=(upa_x..z), V_cam[1]=(unrm_x..z), V_cam[2]=(uu1_x..z)!
            // e0 = V_cam[1] - pa -> store in uv0{x,y,z}; e1 = V_cam[2] - pa -> store in uv1{x,y,z}
            // (uv0..uv1 are still needed for normal map? Wait: for normal map we gather V_tri again from OFF_VTRI_U!)
            v_sub_64(uv0x, unrm_x, upa_x); v_sub_64(uv0y, unrm_y, upa_y); v_sub_64(uv0z, unrm_z, upa_z);
            v_sub_64(uv1x, uu1_x,  upa_x); v_sub_64(uv1y, uu1_y,  upa_y); v_sub_64(uv1z, uu1_z,  upa_z);
            PipeBarrier<PIPE_V>();

            // d00, d01, d11, den
            v_dot3_64(u_d00, uv0x, uv0y, uv0z, uv0x, uv0y, uv0z);
            v_dot3_64(u_d01, uv0x, uv0y, uv0z, uv1x, uv1y, uv1z);
            v_dot3_64(u_d11, uv1x, uv1y, uv1z, uv1x, uv1y, uv1z);
            PipeBarrier<PIPE_V>();

            v_mul_64(utmp0, u_d00, u_d11);
            v_mul_64(utmp1, u_d01, u_d01);
            PipeBarrier<PIPE_V>();
            v_sub_64(utmp2, utmp0, utmp1);  // den
            PipeBarrier<PIPE_V>();
            v_safe_rcp_64(u_inv_den, utmp2, utmp0, MSK_TMP0, (feature_flags & 128) ? 1e-30f : 1e-12f);  // MSK_TMP0 = good_u!
            PipeBarrier<PIPE_V>();

            // Unpack u_good_mask to pixel ub_good_mask!
            v_sel_64(utmp0, MSK_TMP0, OFF_ONES, OFF_ZEROS);
            PipeBarrier<PIPE_V>();
            v_gather_64(utmp1, OFF_U_OFF4, utmp0);
            PipeBarrier<PIPE_V>();
            vcmpvs_gt((__ubuf__ uint8_t*)ub_m(MSK_GOOD).ptr(), ub_f(utmp1).ptr(), 0.5f,
                      (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);

            // u1 = (d11 * e0 - d01 * e1) * inv_den
            // u2 = (d00 * e1 - d01 * e0) * inv_den
            v_mul_64(uu1_x, u_d11, uv0x); v_mul_64(uu1_y, u_d11, uv0y); v_mul_64(uu1_z, u_d11, uv0z);
            v_mul_64(uu2_x, u_d00, uv1x); v_mul_64(uu2_y, u_d00, uv1y); v_mul_64(uu2_z, u_d00, uv1z);
            PipeBarrier<PIPE_V>();
            v_mul_64(utmp0, u_d01, uv1x); v_mul_64(utmp1, u_d01, uv1y); v_mul_64(utmp2, u_d01, uv1z);
            PipeBarrier<PIPE_V>();
            v_sub_64(uu1_x, uu1_x, utmp0); v_sub_64(uu1_y, uu1_y, utmp1); v_sub_64(uu1_z, uu1_z, utmp2);
            PipeBarrier<PIPE_V>();
            v_mul_64(utmp0, u_d01, uv0x); v_mul_64(utmp1, u_d01, uv0y); v_mul_64(utmp2, u_d01, uv0z);
            PipeBarrier<PIPE_V>();
            v_sub_64(uu2_x, uu2_x, utmp0); v_sub_64(uu2_y, uu2_y, utmp1); v_sub_64(uu2_z, uu2_z, utmp2);
            PipeBarrier<PIPE_V>();
            v_mul_64(uu1_x, uu1_x, u_inv_den); v_mul_64(uu1_y, uu1_y, u_inv_den); v_mul_64(uu1_z, uu1_z, u_inv_den);
            v_mul_64(uu2_x, uu2_x, u_inv_den); v_mul_64(uu2_y, uu2_y, u_inv_den); v_mul_64(uu2_z, uu2_z, u_inv_den);

            // nrm = cross(e0, e1), npa = dot(nrm, pa) if any_tb
            if (any_tb) {
                v_mul_64(unrm_x, uv0y, uv1z); v_mul_64(utmp0, uv0z, uv1y);
                v_mul_64(unrm_y, uv0z, uv1x); v_mul_64(utmp1, uv0x, uv1z);
                v_mul_64(unrm_z, uv0x, uv1y); v_mul_64(utmp2, uv0y, uv1x);
                PipeBarrier<PIPE_V>();
                v_sub_64(unrm_x, unrm_x, utmp0);
                v_sub_64(unrm_y, unrm_y, utmp1);
                v_sub_64(unrm_z, unrm_z, utmp2);
                PipeBarrier<PIPE_V>();
                v_dot3_64(u_npa, unrm_x, unrm_y, unrm_z, upa_x, upa_y, upa_z);
            }
            PipeBarrier<PIPE_V>();

            // Unpack u-space pa, u1, u2 (and nrm, npa) to pixel space OFF_P_GEOM
            const uint64_t p_pa_x  = OFF_P_GEOM + 0 * VEC_B,  p_pa_y  = OFF_P_GEOM + 1 * VEC_B,  p_pa_z  = OFF_P_GEOM + 2 * VEC_B;
            const uint64_t p_u1_x  = OFF_P_GEOM + 3 * VEC_B,  p_u1_y  = OFF_P_GEOM + 4 * VEC_B,  p_u1_z  = OFF_P_GEOM + 5 * VEC_B;
            const uint64_t p_u2_x  = OFF_P_GEOM + 6 * VEC_B,  p_u2_y  = OFF_P_GEOM + 7 * VEC_B,  p_u2_z  = OFF_P_GEOM + 8 * VEC_B;
            const uint64_t p_nrm_x = OFF_P_GEOM + 9 * VEC_B,  p_nrm_y = OFF_P_GEOM + 10 * VEC_B, p_nrm_z = OFF_P_GEOM + 11 * VEC_B;
            const uint64_t p_npa   = OFF_P_GEOM + 12 * VEC_B;
            const uint64_t p_tw_x  = OFF_P_GEOM + 13 * VEC_B, p_tw_y  = OFF_P_GEOM + 14 * VEC_B, p_tw_z  = OFF_P_GEOM + 15 * VEC_B;
            const uint64_t p_bw_x  = OFF_P_GEOM + 16 * VEC_B, p_bw_y  = OFF_P_GEOM + 17 * VEC_B, p_bw_z  = OFF_P_GEOM + 18 * VEC_B;
            const uint64_t p_duv1_u = OFF_P_GEOM + 19 * VEC_B, p_duv1_v = OFF_P_GEOM + 20 * VEC_B;
            const uint64_t p_duv2_u = OFF_P_GEOM + 21 * VEC_B, p_duv2_v = OFF_P_GEOM + 22 * VEC_B;

            v_gather_64(p_pa_x, OFF_U_OFF4, upa_x);
            v_gather_64(p_pa_y, OFF_U_OFF4, upa_y);
            v_gather_64(p_pa_z, OFF_U_OFF4, upa_z);
            v_gather_64(p_u1_x, OFF_U_OFF4, uu1_x);
            v_gather_64(p_u1_y, OFF_U_OFF4, uu1_y);
            v_gather_64(p_u1_z, OFF_U_OFF4, uu1_z);
            v_gather_64(p_u2_x, OFF_U_OFF4, uu2_x);
            v_gather_64(p_u2_y, OFF_U_OFF4, uu2_y);
            v_gather_64(p_u2_z, OFF_U_OFF4, uu2_z);
            if (any_tb) {
                v_gather_64(p_nrm_x, OFF_U_OFF4, unrm_x);
                v_gather_64(p_nrm_y, OFF_U_OFF4, unrm_y);
                v_gather_64(p_nrm_z, OFF_U_OFF4, unrm_z);
                v_gather_64(p_npa,   OFF_U_OFF4, u_npa);
            }
            PipeBarrier<PIPE_V>();

            // --------------------------------------------------------------------------------
            // Stage 1b: Pixel Pc, barycentrics (c0, c1, c2), interpolated uv & duv1/duv2
            // --------------------------------------------------------------------------------
            const uint64_t pc_x = OFF_PC + 0 * VEC_B, pc_y = OFF_PC + 1 * VEC_B, pc_z = OFF_PC + 2 * VEC_B;
            const uint64_t c0   = OFF_C + 0 * VEC_B,  c1   = OFF_C + 1 * VEC_B,  c2   = OFF_C + 2 * VEC_B;

            v_sel_64(pc_z, MSK_HIT, OFF_ZBUF, OFF_ONES);
            PipeBarrier<PIPE_V>();
            v_mul_64(pc_x, OFF_RX, pc_z);
            v_mul_64(pc_y, OFF_RY, pc_z);
            PipeBarrier<PIPE_V>();

            const uint64_t e2x = utmp0, e2y = utmp1, e2z = utmp2;
            v_sub_64(e2x, pc_x, p_pa_x);
            v_sub_64(e2y, pc_y, p_pa_y);
            v_sub_64(e2z, pc_z, p_pa_z);
            PipeBarrier<PIPE_V>();

            v_dot3_64(c1, e2x, e2y, e2z, p_u1_x, p_u1_y, p_u1_z);
            v_dot3_64(c2, e2x, e2y, e2z, p_u2_x, p_u2_y, p_u2_z);
            PipeBarrier<PIPE_V>();

            v_clamp_64(c1, c1, 0.0f, 1.0f);
            v_clamp_64(c2, c2, 0.0f, 1.0f);
            PipeBarrier<PIPE_V>();
            // GL8 can cover a pixel just outside the unsnapped shading triangle.
            // Keep the weights on its edge so constant UVs stay constant.
            if ((feature_flags & 128) != 0) {
                v_add_64(utmp0, c1, c2);
                PipeBarrier<PIPE_V>();
                v_maxs_64(utmp0, utmp0, 1.0f);
                PipeBarrier<PIPE_V>();
                v_div_64(c1, c1, utmp0);
                v_div_64(c2, c2, utmp0);
                PipeBarrier<PIPE_V>();
            }
            v_sub_64(c0, OFF_ONES, c1);
            PipeBarrier<PIPE_V>();
            v_sub_64(c0, c0, c2);
            PipeBarrier<PIPE_V>();
            v_clamp_64(c0, c0, 0.0f, 1.0f);

            v_sel_64(c1, MSK_GOOD, c1, OFF_THIRDS);
            v_sel_64(c2, MSK_GOOD, c2, OFF_THIRDS);
            v_sel_64(c0, MSK_GOOD, c0, OFF_THIRDS);
            PipeBarrier<PIPE_V>();

            // Interpolate UV (needed if any texture channel is active)
            const bool any_tex = (any_tb || any_tr || any_tm || any_tn || any_te);
            if (any_tex) {
                const uint64_t uv0u = uv0x, uv0v = uv0y, uv1u = uv1x, uv1v = uv1y, uv2u = uv2x, uv2v = uv2y;
                v_gather_64(uv0u, OFF_U_OFF96, OFF_MATF_U + 3 * 4);
                v_gather_64(uv0v, OFF_U_OFF96, OFF_MATF_U + 4 * 4);
                v_gather_64(uv1u, OFF_U_OFF96, OFF_MATF_U + 5 * 4);
                v_gather_64(uv1v, OFF_U_OFF96, OFF_MATF_U + 6 * 4);
                v_gather_64(uv2u, OFF_U_OFF96, OFF_MATF_U + 7 * 4);
                v_gather_64(uv2v, OFF_U_OFF96, OFF_MATF_U + 8 * 4);
                PipeBarrier<PIPE_V>();

                v_mul_64(OFF_UV + 0 * VEC_B, c0, uv0u);
                v_mul_64(OFF_UV + 1 * VEC_B, c0, uv0v);
                PipeBarrier<PIPE_V>();
                v_mla_64(OFF_UV + 0 * VEC_B, c1, uv1u);
                v_mla_64(OFF_UV + 1 * VEC_B, c1, uv1v);
                PipeBarrier<PIPE_V>();
                v_mla_64(OFF_UV + 0 * VEC_B, c2, uv2u);
                v_mla_64(OFF_UV + 1 * VEC_B, c2, uv2v);

                if (any_tb) {
                    v_sub_64(p_duv1_u, uv1u, uv0u);
                    v_sub_64(p_duv1_v, uv1v, uv0v);
                    v_sub_64(p_duv2_u, uv2u, uv0u);
                    v_sub_64(p_duv2_v, uv2v, uv0v);
                }
                PipeBarrier<PIPE_V>();
            }

            // --------------------------------------------------------------------------------
            // Stage 1c: Vertex normals -> world space (cn_w0..2 -> nw), plus tangent/bitangent
            // --------------------------------------------------------------------------------
            const bool gouraud = (feature_flags & 128) != 0;
            if (gouraud) {
                mujoco_gouraud_64(ent_base_addr, cam_p, n_lights);
            } else {
                const uint64_t r0 = ur0, r1 = ur1, r2 = ur2;
                const uint64_t lnx = uv0x, lny = uv0y, lnz = uv0z;
                const uint64_t w0x = uv1x, w0y = uv1y, w0z = uv1z;
                const uint64_t w1x = uv2x, w1y = uv2y, w1z = uv2z;
                const uint64_t w2x = upa_x, w2y = upa_y, w2z = upa_z;

                for (int32_t vi = 0; vi < 3; ++vi) {
                    const uint64_t cn_off = OFF_MATF_U + (9 + vi * 3) * 4;
                    v_gather_64(lnx, OFF_U_SEQ96, cn_off + 0);
                    v_gather_64(lny, OFF_U_SEQ96, cn_off + 4);
                    v_gather_64(lnz, OFF_U_SEQ96, cn_off + 8);
                    const uint64_t wx = (vi == 0) ? w0x : ((vi == 1) ? w1x : w2x);
                    const uint64_t wy = (vi == 0) ? w0y : ((vi == 1) ? w1y : w2y);
                    const uint64_t wz = (vi == 0) ? w0z : ((vi == 1) ? w1z : w2z);
                    for (int32_t r = 0; r < 3; ++r) {
                        const uint64_t robj_off = ent_base_addr + (12 + r * 3) * 4;
                        v_gather_64(r0, OFF_U_SEQ_ENT, robj_off + 0);
                        v_gather_64(r1, OFF_U_SEQ_ENT, robj_off + 4);
                        v_gather_64(r2, OFF_U_SEQ_ENT, robj_off + 8);
                        PipeBarrier<PIPE_V>();
                        const uint64_t wd = (r == 0) ? wx : ((r == 1) ? wy : wz);
                        v_dot3_64(wd, lnx, lny, lnz, r0, r1, r2);
                        PipeBarrier<PIPE_V>();
                    }
                }
                // Unpack cn_w0..2 to pixel space and blend c0*cnw0 + c1*cnw1 + c2*cnw2
                v_gather_64(utmp0, OFF_U_OFF4, w0x);
                v_gather_64(utmp1, OFF_U_OFF4, w0y);
                v_gather_64(utmp2, OFF_U_OFF4, w0z);
                PipeBarrier<PIPE_V>();
                v_mul_64(OFF_NW + 0 * VEC_B, c0, utmp0);
                v_mul_64(OFF_NW + 1 * VEC_B, c0, utmp1);
                v_mul_64(OFF_NW + 2 * VEC_B, c0, utmp2);
                PipeBarrier<PIPE_V>();

                v_gather_64(utmp0, OFF_U_OFF4, w1x);
                v_gather_64(utmp1, OFF_U_OFF4, w1y);
                v_gather_64(utmp2, OFF_U_OFF4, w1z);
                PipeBarrier<PIPE_V>();
                v_mla_64(OFF_NW + 0 * VEC_B, c1, utmp0);
                v_mla_64(OFF_NW + 1 * VEC_B, c1, utmp1);
                v_mla_64(OFF_NW + 2 * VEC_B, c1, utmp2);
                PipeBarrier<PIPE_V>();

                v_gather_64(utmp0, OFF_U_OFF4, w2x);
                v_gather_64(utmp1, OFF_U_OFF4, w2y);
                v_gather_64(utmp2, OFF_U_OFF4, w2z);
                PipeBarrier<PIPE_V>();
                v_mla_64(OFF_NW + 0 * VEC_B, c2, utmp0);
                v_mla_64(OFF_NW + 1 * VEC_B, c2, utmp1);
                v_mla_64(OFF_NW + 2 * VEC_B, c2, utmp2);
                PipeBarrier<PIPE_V>();

                v_norm3_64(OFF_NW + 0 * VEC_B, OFF_NW + 1 * VEC_B, OFF_NW + 2 * VEC_B, utmp0);
                PipeBarrier<PIPE_V>();
            }

            // Tangent & Bitangent in u-space if any_tn
            if (any_tn) {
                // Local vertices e1_l = v1 - v0, e2_l = v2 - v0
                v_gather_64(uv0x, OFF_U_SEQ96, OFF_VTRI_U + 0);
                v_gather_64(uv0y, OFF_U_SEQ96, OFF_VTRI_U + 4);
                v_gather_64(uv0z, OFF_U_SEQ96, OFF_VTRI_U + 8);
                v_gather_64(uv1x, OFF_U_SEQ96, OFF_VTRI_U + 32);
                v_gather_64(uv1y, OFF_U_SEQ96, OFF_VTRI_U + 36);
                v_gather_64(uv1z, OFF_U_SEQ96, OFF_VTRI_U + 40);
                v_gather_64(uv2x, OFF_U_SEQ96, OFF_VTRI_U + 64);
                v_gather_64(uv2y, OFF_U_SEQ96, OFF_VTRI_U + 68);
                v_gather_64(uv2z, OFF_U_SEQ96, OFF_VTRI_U + 72);
                PipeBarrier<PIPE_V>();
                v_sub_64(uv1x, uv1x, uv0x); v_sub_64(uv1y, uv1y, uv0y); v_sub_64(uv1z, uv1z, uv0z);  // e1_l
                v_sub_64(uv2x, uv2x, uv0x); v_sub_64(uv2y, uv2y, uv0y); v_sub_64(uv2z, uv2z, uv0z);  // e2_l

                // UVs in u-space -> duv1, duv2
                const uint64_t u_u0 = upa_x, u_v0 = upa_y, u_u1 = uu1_x, u_v1 = uu1_y, u_u2 = uu2_x, u_v2 = uu2_y;
                v_gather_64(u_u0, OFF_U_SEQ96, OFF_MATF_U + 3 * 4);
                v_gather_64(u_v0, OFF_U_SEQ96, OFF_MATF_U + 4 * 4);
                v_gather_64(u_u1, OFF_U_SEQ96, OFF_MATF_U + 5 * 4);
                v_gather_64(u_v1, OFF_U_SEQ96, OFF_MATF_U + 6 * 4);
                v_gather_64(u_u2, OFF_U_SEQ96, OFF_MATF_U + 7 * 4);
                v_gather_64(u_v2, OFF_U_SEQ96, OFF_MATF_U + 8 * 4);
                PipeBarrier<PIPE_V>();

                const uint64_t du1 = u_u1, dv1 = u_v1, du2 = u_u2, dv2 = u_v2;
                v_sub_64(du1, u_u1, u_u0); v_sub_64(dv1, u_v1, u_v0);
                v_sub_64(du2, u_u2, u_u0); v_sub_64(dv2, u_v2, u_v0);
                PipeBarrier<PIPE_V>();

                // det_n = du1 * dv2 - du2 * dv1
                v_mul_64(utmp0, du1, dv2);
                v_mul_64(utmp1, du2, dv1);
                PipeBarrier<PIPE_V>();
                v_sub_64(utmp2, utmp0, utmp1);
                PipeBarrier<PIPE_V>();
                v_abs_64(utmp0, utmp2);
                PipeBarrier<PIPE_V>();
                vcmpvs_gt((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(utmp0).ptr(), 1e-12f,
                          (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
                v_sel_64(utmp0, MSK_TMP0, utmp2, OFF_ONES);
                PipeBarrier<PIPE_V>();
                v_div_64(utmp1, OFF_ONES, utmp0);
                PipeBarrier<PIPE_V>();
                v_sel_64(utmp1, MSK_TMP0, utmp1, OFF_ZEROS);  // inv_det (0 when |det_n| <= 1e-12)
                PipeBarrier<PIPE_V>();

                // tg_l = (e1_l * dv2 - e2_l * dv1) * inv_det -> uv0{x,y,z}
                // bg_l = (e2_l * du1 - e1_l * du2) * inv_det -> upa_{x,y,z}
                const uint64_t tgx = uv0x, tgy = uv0y, tgz = uv0z;
                const uint64_t bgx = upa_x, bgy = upa_y, bgz = upa_z;
                v_mul_64(tgx, uv1x, dv2); v_mul_64(tgy, uv1y, dv2); v_mul_64(tgz, uv1z, dv2);
                v_mul_64(bgx, uv2x, du1); v_mul_64(bgy, uv2y, du1); v_mul_64(bgz, uv2z, du1);
                PipeBarrier<PIPE_V>();
                v_mul_64(utmp0, uv2x, dv1); v_mul_64(utmp2, uv1x, du2);
                PipeBarrier<PIPE_V>();
                v_sub_64(tgx, tgx, utmp0); v_sub_64(bgx, bgx, utmp2);
                PipeBarrier<PIPE_V>();
                v_mul_64(utmp0, uv2y, dv1); v_mul_64(utmp2, uv1y, du2);
                PipeBarrier<PIPE_V>();
                v_sub_64(tgy, tgy, utmp0); v_sub_64(bgy, bgy, utmp2);
                PipeBarrier<PIPE_V>();
                v_mul_64(utmp0, uv2z, dv1); v_mul_64(utmp2, uv1z, du2);
                PipeBarrier<PIPE_V>();
                v_sub_64(tgz, tgz, utmp0); v_sub_64(bgz, bgz, utmp2);
                PipeBarrier<PIPE_V>();

                v_mul_64(tgx, tgx, utmp1); v_mul_64(tgy, tgy, utmp1); v_mul_64(tgz, tgz, utmp1);
                v_mul_64(bgx, bgx, utmp1); v_mul_64(bgy, bgy, utmp1); v_mul_64(bgz, bgz, utmp1);
                PipeBarrier<PIPE_V>();

                // Rotate by R_obj -> u_tw (unrm_{x,y,z}), u_bw (uu1_{x,y,z}), normalize
                for (int32_t r = 0; r < 3; ++r) {
                    const uint64_t robj_off = ent_base_addr + (12 + r * 3) * 4;
                    v_gather_64(ur0, OFF_U_SEQ_ENT, robj_off + 0);
                    v_gather_64(ur1, OFF_U_SEQ_ENT, robj_off + 4);
                    v_gather_64(ur2, OFF_U_SEQ_ENT, robj_off + 8);
                    PipeBarrier<PIPE_V>();
                    const uint64_t twd = (r == 0) ? unrm_x : ((r == 1) ? unrm_y : unrm_z);
                    const uint64_t bwd = (r == 0) ? uu1_x  : ((r == 1) ? uu1_y  : uu1_z);
                    v_dot3_64(twd, tgx, tgy, tgz, ur0, ur1, ur2);
                    v_dot3_64(bwd, bgx, bgy, bgz, ur0, ur1, ur2);
                    PipeBarrier<PIPE_V>();
                }
                v_norm3_64(unrm_x, unrm_y, unrm_z, utmp0);
                PipeBarrier<PIPE_V>();
                v_norm3_64(uu1_x, uu1_y, uu1_z, utmp0);
                PipeBarrier<PIPE_V>();

                // Unpack tw, bw to pixel space
                v_gather_64(p_tw_x, OFF_U_OFF4, unrm_x);
                v_gather_64(p_tw_y, OFF_U_OFF4, unrm_y);
                v_gather_64(p_tw_z, OFF_U_OFF4, unrm_z);
                v_gather_64(p_bw_x, OFF_U_OFF4, uu1_x);
                v_gather_64(p_bw_y, OFF_U_OFF4, uu1_y);
                v_gather_64(p_bw_z, OFF_U_OFF4, uu1_z);
                PipeBarrier<PIPE_V>();

                // good_n = (|tw.x|+|tw.y|+|tw.z| > 0) & (|bw.x|+|bw.y|+|bw.z| > 0)
                v_abs_64(utmp0, p_tw_x); v_abs_64(utmp1, p_tw_y); v_abs_64(utmp2, p_tw_z);
                PipeBarrier<PIPE_V>();
                v_add_64(utmp0, utmp0, utmp1);
                PipeBarrier<PIPE_V>();
                v_add_64(utmp0, utmp0, utmp2);
                PipeBarrier<PIPE_V>();
                vcmpvs_gt((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(utmp0).ptr(), 0.0f,
                          (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);

                v_abs_64(utmp0, p_bw_x); v_abs_64(utmp1, p_bw_y); v_abs_64(utmp2, p_bw_z);
                PipeBarrier<PIPE_V>();
                v_add_64(utmp0, utmp0, utmp1);
                PipeBarrier<PIPE_V>();
                v_add_64(utmp0, utmp0, utmp2);
                PipeBarrier<PIPE_V>();
                vcmpvs_gt((__ubuf__ uint8_t*)ub_m(MSK_TMP1).ptr(), ub_f(utmp0).ptr(), 0.0f,
                          (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
                PipeBarrier<PIPE_ALL>();
                const uint64_t gn_bits = ub_m(MSK_TMP0).load(0) & ub_m(MSK_TMP1).load(0);
                set_mask_u64(MSK_GOODN, gn_bits);
                PipeBarrier<PIPE_ALL>();
            }

            // --------------------------------------------------------------------------------
            // Barycentrics are dead. Reuse their three vectors for GL_MODULATE texels.
            const bool modulate = (feature_flags & 64) != 0;
            if (modulate) {
                v_copy_64(c0, OFF_ONES); v_copy_64(c1, OFF_ONES); v_copy_64(c2, OFF_ONES);
                PipeBarrier<PIPE_V>();
            }
            // Stage 2: Texture Sampling (per-channel skipped when disabled in tile)
            // --------------------------------------------------------------------------------
            if (any_tb) {
                // Compute analytic UV derivatives dux, duy
                const uint64_t t0 = OFF_SCRATCH + 0 * VEC_B, t1 = OFF_SCRATCH + 1 * VEC_B, t2 = OFF_SCRATCH + 2 * VEC_B;
                const uint64_t dn_p = OFF_SCRATCH + 3 * VEC_B, dn_x = OFF_SCRATCH + 4 * VEC_B, dn_y = OFF_SCRATCH + 5 * VEC_B;
                const uint64_t zp   = OFF_SCRATCH + 6 * VEC_B, zx   = OFF_SCRATCH + 7 * VEC_B, zy   = OFF_SCRATCH + 8 * VEC_B;
                const uint64_t dzx  = OFF_SCRATCH + 9 * VEC_B, dzy  = OFF_SCRATCH + 10 * VEC_B, gm_f = OFF_SCRATCH + 11 * VEC_B;

                v_mul_64(dn_p, p_nrm_x, OFF_RX);
                PipeBarrier<PIPE_V>();
                v_mla_64(dn_p, p_nrm_y, OFF_RY);
                PipeBarrier<PIPE_V>();
                v_add_64(dn_p, dn_p, p_nrm_z);
                PipeBarrier<PIPE_V>();
                v_muls_64(t0, p_nrm_x, inv_fx);
                v_muls_64(t1, p_nrm_y, inv_fy);
                PipeBarrier<PIPE_V>();
                v_add_64(dn_x, dn_p, t0);
                v_add_64(dn_y, dn_p, t1);
                PipeBarrier<PIPE_V>();

                v_safe_rcp_64(t0, dn_p, t2, MSK_TMP0, 1e-12f);
                PipeBarrier<PIPE_V>();
                v_safe_rcp_64(t1, dn_x, t2, MSK_TMP0, 1e-12f);
                PipeBarrier<PIPE_V>();
                v_mul_64(zp, p_npa, t0);
                v_mul_64(zx, p_npa, t1);
                PipeBarrier<PIPE_V>();
                v_safe_rcp_64(t0, dn_y, t2, MSK_TMP0, 1e-12f);
                PipeBarrier<PIPE_V>();
                v_mul_64(zy, p_npa, t0);
                PipeBarrier<PIPE_V>();

                v_sub_64(dzx, zx, zp);
                v_sub_64(dzy, zy, zp);
                PipeBarrier<PIPE_ALL>();
                const uint64_t gm_bits = ub_m(MSK_HIT).load(0) & ub_m(MSK_GOOD).load(0);
                set_mask_u64(MSK_TMP0, gm_bits);
                PipeBarrier<PIPE_ALL>();
                v_sel_64(gm_f, MSK_TMP0, OFF_ONES, OFF_ZEROS);
                PipeBarrier<PIPE_V>();

                // dpx0 = dzx * rx + zx * inv_fx, dpx1 = dzx * ry
                // dw1x = (dpx0 * u1x + dpx1 * u1y + dzx * u1z) * gm_f
                // dw2x = (dpx0 * u2x + dpx1 * u2y + dzx * u2z) * gm_f
                v_mul_64(t0, dzx, OFF_RX);
                v_muls_64(t1, zx, inv_fx);
                v_mul_64(t2, dzx, OFF_RY);  // dpx1
                PipeBarrier<PIPE_V>();
                v_add_64(t0, t0, t1);       // dpx0
                PipeBarrier<PIPE_V>();

                const uint64_t dw1x = OFF_TEX_WORK + 0 * VEC_B, dw2x = OFF_TEX_WORK + 1 * VEC_B;
                v_dot3_64(dw1x, t0, t2, dzx, p_u1_x, p_u1_y, p_u1_z);
                v_dot3_64(dw2x, t0, t2, dzx, p_u2_x, p_u2_y, p_u2_z);
                PipeBarrier<PIPE_V>();
                v_mul_64(dw1x, dw1x, gm_f);
                v_mul_64(dw2x, dw2x, gm_f);

                // dpy0 = dzy * rx, dpy1 = dzy * ry + zy * inv_fy
                v_mul_64(t0, dzy, OFF_RX);  // dpy0
                v_mul_64(t1, dzy, OFF_RY);
                v_muls_64(t2, zy, inv_fy);
                PipeBarrier<PIPE_V>();
                v_add_64(t1, t1, t2);       // dpy1
                PipeBarrier<PIPE_V>();

                const uint64_t dw1y = OFF_TEX_WORK + 2 * VEC_B, dw2y = OFF_TEX_WORK + 3 * VEC_B;
                v_dot3_64(dw1y, t0, t1, dzy, p_u1_x, p_u1_y, p_u1_z);
                v_dot3_64(dw2y, t0, t1, dzy, p_u2_x, p_u2_y, p_u2_z);
                PipeBarrier<PIPE_V>();
                v_mul_64(dw1y, dw1y, gm_f);
                v_mul_64(dw2y, dw2y, gm_f);
                PipeBarrier<PIPE_V>();

                // dux = dw1x * duv1 + dw2x * duv2; duy = dw1y * duv1 + dw2y * duv2
                v_mul_64(OFF_DUV + 0 * VEC_B, dw1x, p_duv1_u);
                v_mul_64(OFF_DUV + 1 * VEC_B, dw1x, p_duv1_v);
                v_mul_64(OFF_DUV + 2 * VEC_B, dw1y, p_duv1_u);
                v_mul_64(OFF_DUV + 3 * VEC_B, dw1y, p_duv1_v);
                PipeBarrier<PIPE_V>();
                v_mla_64(OFF_DUV + 0 * VEC_B, dw2x, p_duv2_u);
                v_mla_64(OFF_DUV + 1 * VEC_B, dw2x, p_duv2_v);
                v_mla_64(OFF_DUV + 2 * VEC_B, dw2y, p_duv2_u);
                v_mla_64(OFF_DUV + 3 * VEC_B, dw2y, p_duv2_v);
                PipeBarrier<PIPE_ALL>();

                // Build tb_mask and lookup level-0 dimensions (tw0, th0, maxl) for tb >= 0
                uint64_t tb_bits = 0ULL;
                const auto tb_ub = ub_i(OFF_TB);
                const auto twf = ub_f(OFF_TW_F), thf = ub_f(OFF_TH_F), maxlf = ub_f(OFF_MAXL_F);
                int32_t maxl_arr[64];
                if (total_mips <= 512) {
                    const auto m = Tensor<int64_t, Position::UB>(OFF_MIP_META);
                    for (int32_t i = 0; i < valid; ++i) {
                        if (!((hit_bits >> i) & 1ULL)) { twf.store(i, 1.0f); thf.store(i, 1.0f); maxlf.store(i, 0.0f); maxl_arr[i] = 1; continue; }
                        const int32_t tt = tb_ub.load(i);
                        if (tt >= 0 && tt < ntex) {
                            tb_bits |= (1ULL << i);
                            const int64_t b = (int64_t)tt * (int64_t)max_levels * 4LL;
                            thf.store(i, (float)m.load(b + 0));
                            twf.store(i, (float)m.load(b + 1));
                            const int32_t ml = (int32_t)m.load(b + 3);
                            maxl_arr[i] = (ml >= 1) ? ml : 1;
                            maxlf.store(i, (float)(maxl_arr[i] - 1));
                        } else {
                            if (tt >= ntex) sample_err = 1;
                            twf.store(i, 1.0f); thf.store(i, 1.0f); maxlf.store(i, 0.0f); maxl_arr[i] = 1;
                        }
                    }
                } else {
                    for (int32_t i = 0; i < valid; ++i) {
                        if (!((hit_bits >> i) & 1ULL)) { twf.store(i, 1.0f); thf.store(i, 1.0f); maxlf.store(i, 0.0f); maxl_arr[i] = 1; continue; }
                        const int32_t tt = tb_ub.load(i);
                        if (tt >= 0 && tt < ntex) {
                            tb_bits |= (1ULL << i);
                            int32_t th0, tw0, ml; int64_t loff0;
                            fetch_mip_meta_row(tt * max_levels, total_mips, mip_meta, th0, tw0, loff0, ml);
                            thf.store(i, (float)th0); twf.store(i, (float)tw0);
                            maxl_arr[i] = (ml >= 1) ? ml : 1;
                            maxlf.store(i, (float)(maxl_arr[i] - 1));
                        } else {
                            if (tt >= ntex) sample_err = 1;
                            twf.store(i, 1.0f); thf.store(i, 1.0f); maxlf.store(i, 0.0f); maxl_arr[i] = 1;
                        }
                    }
                }
                for (int32_t i = valid; i < 64; ++i) { twf.store(i, 1.0f); thf.store(i, 1.0f); maxlf.store(i, 0.0f); maxl_arr[i] = 1; }
                set_mask_u64(MSK_TB, tb_bits);
                PipeBarrier<PIPE_ALL>();

                if (tb_bits != 0ULL) {
                    // rho = max(sqrt((dux_u*tw0)^2 + (dux_v*th0)^2), sqrt((duy_u*tw0)^2 + (duy_v*th0)^2))
                    v_mul_64(t0, OFF_DUV + 0 * VEC_B, OFF_TW_F);
                    v_mul_64(t1, OFF_DUV + 1 * VEC_B, OFF_TH_F);
                    v_mul_64(t2, OFF_DUV + 2 * VEC_B, OFF_TW_F);
                    v_mul_64(zp, OFF_DUV + 3 * VEC_B, OFF_TH_F);
                    PipeBarrier<PIPE_V>();
                    v_mul_64(t0, t0, t0);
                    v_mul_64(t1, t1, t1);
                    v_mul_64(t2, t2, t2);
                    v_mul_64(zp, zp, zp);
                    PipeBarrier<PIPE_V>();
                    v_add_64(t0, t0, t1);
                    v_add_64(t2, t2, zp);
                    PipeBarrier<PIPE_V>();
                    v_sqrt_64(t0, t0);
                    v_sqrt_64(t2, t2);
                    PipeBarrier<PIPE_V>();
                    v_max_64(t0, t0, t2);
                    PipeBarrier<PIPE_V>();
                    v_maxs_64(t0, t0, 1e-8f);
                    PipeBarrier<PIPE_V>();
                    v_ln_64(t0, t0);
                    PipeBarrier<PIPE_V>();
                    v_muls_64(t0, t0, 1.4426950408889634f);  // log2(rho)
                    PipeBarrier<PIPE_V>();
                    v_maxs_64(t0, t0, 0.0f);
                    PipeBarrier<PIPE_V>();
                    v_min_64(OFF_LOD_F, t0, OFF_MAXL_F);
                    PipeBarrier<PIPE_V>();

                    // l0 = floor(lod), frac = lod - l0
                    ResetMask();
                    vconv_f322s32f(ub_i(OFF_L0_I).ptr(), ub_f(OFF_LOD_F).ptr(), (uint8_t)1, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vconv_s322f32(ub_f(t1).ptr(), ub_i(OFF_L0_I).ptr(), (uint8_t)1, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    v_sub_64(OFF_FRAC_F, OFF_LOD_F, t1);
                    PipeBarrier<PIPE_ALL>();

                    // Determine l1 = min(l0 + 1, maxl - 1) & check if any active lane needs l1 != l0
                    const auto l0_ub = ub_i(OFF_L0_I);
                    const auto l1_ub = ub_i(OFF_L1_I);
                    uint64_t l1_diff_bits = 0ULL;
                    for (int32_t i = 0; i < valid; ++i) {
                        if ((tb_bits >> i) & 1ULL) {
                            int32_t l0v = l0_ub.load(i);
                            if (l0v < 0) l0v = 0;
                            if (l0v >= maxl_arr[i]) l0v = maxl_arr[i] - 1;
                            int32_t l1v = (l0v + 1 < maxl_arr[i]) ? (l0v + 1) : (maxl_arr[i] - 1);
                            l0_ub.store(i, l0v);
                            l1_ub.store(i, l1v);
                            if (l1v != l0v) l1_diff_bits |= (1ULL << i);
                        } else {
                            l0_ub.store(i, 0);
                            l1_ub.store(i, 0);
                        }
                    }
                    PipeBarrier<PIPE_ALL>();

                    // Sample c0 into OFF_OUT_RGB (temporarily unused during Stage 2!)
                    const uint64_t c0_r = OFF_OUT_RGB + 0 * VEC_B;
                    const uint64_t c0_g = OFF_OUT_RGB + 1 * VEC_B;
                    const uint64_t c0_b = OFF_OUT_RGB + 2 * VEC_B;
                    v_dup_64(c0_r, 0.0f);
                    v_dup_64(c0_g, 0.0f);
                    v_dup_64(c0_b, 0.0f);
                    PipeBarrier<PIPE_ALL>();
                    sample_bilinear_64(tb_bits, OFF_TB, OFF_L0_I, false, true, ntex, max_levels, atlas_texels,
                                       buf4, mip_meta, cached_mip_idx, sample_err, c0_r, c0_g, c0_b);

                    if (l1_diff_bits != 0ULL) {
                        // Sample c1 into OFF_XW (temporarily unused during Stage 2!)
                        const uint64_t c1_r = OFF_XW + 0 * VEC_B;
                        const uint64_t c1_g = OFF_XW + 1 * VEC_B;
                        const uint64_t c1_b = OFF_XW + 2 * VEC_B;
                        v_dup_64(c1_r, 0.0f);
                        v_dup_64(c1_g, 0.0f);
                        v_dup_64(c1_b, 0.0f);
                        PipeBarrier<PIPE_ALL>();
                        sample_bilinear_64(l1_diff_bits, OFF_TB, OFF_L1_I, false, true, ntex, max_levels, atlas_texels,
                                           buf4, mip_meta, cached_mip_idx, sample_err, c1_r, c1_g, c1_b);
                        // Blend c0*(1-frac) + c1*frac (for l1 == l0, frac == 0 -> just keep c0)
                        set_mask_u64(MSK_TMP0, l1_diff_bits);
                        PipeBarrier<PIPE_ALL>();
                        v_sel_64(c1_r, MSK_TMP0, c1_r, c0_r);
                        v_sel_64(c1_g, MSK_TMP0, c1_g, c0_g);
                        v_sel_64(c1_b, MSK_TMP0, c1_b, c0_b);
                        v_sub_64(t0, OFF_ONES, OFF_FRAC_F);
                        PipeBarrier<PIPE_V>();
                        v_mul_64(c0_r, c0_r, t0);
                        v_mul_64(c0_g, c0_g, t0);
                        v_mul_64(c0_b, c0_b, t0);
                        PipeBarrier<PIPE_V>();
                        v_mla_64(c0_r, c1_r, OFF_FRAC_F);
                        v_mla_64(c0_g, c1_g, OFF_FRAC_F);
                        v_mla_64(c0_b, c1_b, OFF_FRAC_F);
                        PipeBarrier<PIPE_V>();
                    }
                    if (modulate) {
                        v_sel_64(c0, MSK_TB, c0_r, OFF_ONES);
                        v_sel_64(c1, MSK_TB, c0_g, OFF_ONES);
                        v_sel_64(c2, MSK_TB, c0_b, OFF_ONES);
                    } else {
                        v_sel_64(OFF_ALB + 0 * VEC_B, MSK_TB, c0_r, OFF_ALB + 0 * VEC_B);
                        v_sel_64(OFF_ALB + 1 * VEC_B, MSK_TB, c0_g, OFF_ALB + 1 * VEC_B);
                        v_sel_64(OFF_ALB + 2 * VEC_B, MSK_TB, c0_b, OFF_ALB + 2 * VEC_B);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }

            // Roughness map (mip 0, R only)
            if (any_tr) {
                PipeBarrier<PIPE_ALL>();
                uint64_t tr_bits = 0ULL;
                const auto tr_ub = ub_i(OFF_TR);
                for (int32_t i = 0; i < valid; ++i) {
                    if ((hit_bits >> i) & 1ULL) {
                        const int32_t tt = tr_ub.load(i);
                        if (tt >= 0 && tt < ntex) tr_bits |= (1ULL << i);
                        else if (tt >= ntex) sample_err = 1;
                    }
                }
                if (tr_bits != 0ULL) {
                    const uint64_t sr = OFF_OUT_RGB + 0 * VEC_B;
                    sample_bilinear_64(tr_bits, OFF_TR, OFF_L0_I, true, false, ntex, max_levels, atlas_texels,
                                       buf4, mip_meta, cached_mip_idx, sample_err, sr, sr, sr);
                    set_mask_u64(MSK_TMP0, tr_bits);
                    PipeBarrier<PIPE_ALL>();
                    v_sel_64(OFF_ROUGH, MSK_TMP0, sr, OFF_ROUGH);
                    PipeBarrier<PIPE_V>();
                }
            }

            // Metallic map (mip 0, R only)
            if (any_tm) {
                PipeBarrier<PIPE_ALL>();
                uint64_t tm_bits = 0ULL;
                const auto tm_ub = ub_i(OFF_TM);
                for (int32_t i = 0; i < valid; ++i) {
                    if ((hit_bits >> i) & 1ULL) {
                        const int32_t tt = tm_ub.load(i);
                        if (tt >= 0 && tt < ntex) tm_bits |= (1ULL << i);
                        else if (tt >= ntex) sample_err = 1;
                    }
                }
                if (tm_bits != 0ULL) {
                    const uint64_t sm = OFF_OUT_RGB + 0 * VEC_B;
                    sample_bilinear_64(tm_bits, OFF_TM, OFF_L0_I, true, false, ntex, max_levels, atlas_texels,
                                       buf4, mip_meta, cached_mip_idx, sample_err, sm, sm, sm);
                    set_mask_u64(MSK_TMP0, tm_bits);
                    PipeBarrier<PIPE_ALL>();
                    v_sel_64(OFF_METAL, MSK_TMP0, sm, OFF_METAL);
                    PipeBarrier<PIPE_V>();
                }
            }

            // Emissive map (mip 0, RGB)
            if (any_te) {
                PipeBarrier<PIPE_ALL>();
                uint64_t te_bits = 0ULL;
                const auto te_ub = ub_i(OFF_TE);
                for (int32_t i = 0; i < valid; ++i) {
                    if ((hit_bits >> i) & 1ULL) {
                        const int32_t tt = te_ub.load(i);
                        if (tt >= 0 && tt < ntex) te_bits |= (1ULL << i);
                        else if (tt >= ntex) sample_err = 1;
                    }
                }
                if (te_bits != 0ULL) {
                    const uint64_t er = OFF_OUT_RGB + 0 * VEC_B, eg = OFF_OUT_RGB + 1 * VEC_B, eb = OFF_OUT_RGB + 2 * VEC_B;
                    sample_bilinear_64(te_bits, OFF_TE, OFF_L0_I, true, true, ntex, max_levels, atlas_texels,
                                       buf4, mip_meta, cached_mip_idx, sample_err, er, eg, eb);
                    set_mask_u64(MSK_TMP0, te_bits);
                    PipeBarrier<PIPE_ALL>();
                    v_sel_64(OFF_EMIS + 0 * VEC_B, MSK_TMP0, er, OFF_EMIS + 0 * VEC_B);
                    v_sel_64(OFF_EMIS + 1 * VEC_B, MSK_TMP0, eg, OFF_EMIS + 1 * VEC_B);
                    v_sel_64(OFF_EMIS + 2 * VEC_B, MSK_TMP0, eb, OFF_EMIS + 2 * VEC_B);
                    PipeBarrier<PIPE_V>();
                }
            }

            // Normal map (mip 0, RGB + TBN apply)
            if (any_tn) {
                PipeBarrier<PIPE_ALL>();
                uint64_t tn_bits = 0ULL;
                const auto tn_ub = ub_i(OFF_TN);
                for (int32_t i = 0; i < valid; ++i) {
                    if ((hit_bits >> i) & 1ULL) {
                        const int32_t tt = tn_ub.load(i);
                        if (tt >= 0 && tt < ntex) tn_bits |= (1ULL << i);
                        else if (tt >= ntex) sample_err = 1;
                    }
                }
                const uint64_t goodn_bits = tn_bits & ub_m(MSK_GOODN).load(0);
                if (goodn_bits != 0ULL) {
                    const uint64_t nsr = OFF_OUT_RGB + 0 * VEC_B, nsg = OFF_OUT_RGB + 1 * VEC_B, nsb = OFF_OUT_RGB + 2 * VEC_B;
                    sample_bilinear_64(goodn_bits, OFF_TN, OFF_L0_I, true, true, ntex, max_levels, atlas_texels,
                                       buf4, mip_meta, cached_mip_idx, sample_err, nsr, nsg, nsb);
                    // tv = ns * 2.0 - 1.0
                    v_muls_64(nsr, nsr, 2.0f); v_muls_64(nsg, nsg, 2.0f); v_muls_64(nsb, nsb, 2.0f);
                    PipeBarrier<PIPE_V>();
                    v_adds_64(nsr, nsr, -1.0f); v_adds_64(nsg, nsg, -1.0f); v_adds_64(nsb, nsb, -1.0f);
                    PipeBarrier<PIPE_V>();
                    // nn = normalize(tw * tv.x + bw * tv.y + nw * tv.z) -> into XW temp
                    const uint64_t nnx = OFF_XW + 0 * VEC_B, nny = OFF_XW + 1 * VEC_B, nnz = OFF_XW + 2 * VEC_B;
                    v_mul_64(nnx, p_tw_x, nsr); v_mul_64(nny, p_tw_y, nsr); v_mul_64(nnz, p_tw_z, nsr);
                    PipeBarrier<PIPE_V>();
                    v_mla_64(nnx, p_bw_x, nsg); v_mla_64(nny, p_bw_y, nsg); v_mla_64(nnz, p_bw_z, nsg);
                    PipeBarrier<PIPE_V>();
                    v_mla_64(nnx, OFF_NW + 0 * VEC_B, nsb);
                    v_mla_64(nny, OFF_NW + 1 * VEC_B, nsb);
                    v_mla_64(nnz, OFF_NW + 2 * VEC_B, nsb);
                    PipeBarrier<PIPE_V>();
                    v_norm3_64(nnx, nny, nnz, OFF_SCRATCH);
                    set_mask_u64(MSK_TMP0, goodn_bits);
                    PipeBarrier<PIPE_ALL>();
                    v_sel_64(OFF_NW + 0 * VEC_B, MSK_TMP0, nnx, OFF_NW + 0 * VEC_B);
                    v_sel_64(OFF_NW + 1 * VEC_B, MSK_TMP0, nny, OFF_NW + 1 * VEC_B);
                    v_sel_64(OFF_NW + 2 * VEC_B, MSK_TMP0, nnz, OFF_NW + 2 * VEC_B);
                    PipeBarrier<PIPE_V>();
                }
            }

            // --------------------------------------------------------------------------------
            // Stage 3: World position Xw, View dir Vd, Normal flip, 3x3 PCF Shadow, GGX PBR
            // --------------------------------------------------------------------------------
            const uint64_t out_r = OFF_OUT_RGB + 0 * VEC_B, out_g = OFF_OUT_RGB + 1 * VEC_B, out_b = OFF_OUT_RGB + 2 * VEC_B;
            if (gouraud) {
                v_copy_64(out_r, OFF_NW);
                v_copy_64(out_g, OFF_NW + VEC_B);
                v_copy_64(out_b, OFF_NW + 2 * VEC_B);
                PipeBarrier<PIPE_V>();
            } else {
                const uint64_t xwx = OFF_XW + 0 * VEC_B, xwy = OFF_XW + 1 * VEC_B, xwz = OFF_XW + 2 * VEC_B;
                const uint64_t vdx = OFF_VD + 0 * VEC_B, vdy = OFF_VD + 1 * VEC_B, vdz = OFF_VD + 2 * VEC_B;
                const uint64_t nwx = OFF_NW + 0 * VEC_B, nwy = OFF_NW + 1 * VEC_B, nwz = OFF_NW + 2 * VEC_B;
                const uint64_t s0  = OFF_SCRATCH + 0 * VEC_B, s1 = OFF_SCRATCH + 1 * VEC_B, s2 = OFF_SCRATCH + 2 * VEC_B;
                const uint64_t s3  = OFF_SCRATCH + 3 * VEC_B, s4 = OFF_SCRATCH + 4 * VEC_B, s5 = OFF_SCRATCH + 5 * VEC_B;

                // Xw = Pc @ Rwc^T + cam_p  (row r of Rwc: Rwc[r][0]*Pc_x + Rwc[r][1]*Pc_y + Rwc[r][2]*Pc_z + cam_p[r])
                v_dup_64(xwx, cam_p[0]); v_dup_64(xwy, cam_p[1]); v_dup_64(xwz, cam_p[2]);
                PipeBarrier<PIPE_V>();
                v_axpy_64(xwx, pc_x, Rwc[0][0]); v_axpy_64(xwy, pc_x, Rwc[1][0]); v_axpy_64(xwz, pc_x, Rwc[2][0]);
                PipeBarrier<PIPE_V>();
                v_axpy_64(xwx, pc_y, Rwc[0][1]); v_axpy_64(xwy, pc_y, Rwc[1][1]); v_axpy_64(xwz, pc_y, Rwc[2][1]);
                PipeBarrier<PIPE_V>();
                v_axpy_64(xwx, pc_z, Rwc[0][2]); v_axpy_64(xwy, pc_z, Rwc[1][2]); v_axpy_64(xwz, pc_z, Rwc[2][2]);
                PipeBarrier<PIPE_V>();

                // Vd = normalize(cam_p - Xw)
                v_muls_64(vdx, xwx, -1.0f); v_muls_64(vdy, xwy, -1.0f); v_muls_64(vdz, xwz, -1.0f);
                PipeBarrier<PIPE_V>();
                v_adds_64(vdx, vdx, cam_p[0]); v_adds_64(vdy, vdy, cam_p[1]); v_adds_64(vdz, vdz, cam_p[2]);
                PipeBarrier<PIPE_V>();
                v_norm3_64(vdx, vdy, vdz, s0);
                PipeBarrier<PIPE_V>();

                // Two-sided normal flip: if dot(nw, Vd) < 0 -> nw = -nw
                v_dot3_64(s0, nwx, nwy, nwz, vdx, vdy, vdz);
                PipeBarrier<PIPE_V>();
                vcmpvs_lt((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(s0).ptr(), 0.0f,
                          (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
                v_muls_64(s1, nwx, -1.0f); v_muls_64(s2, nwy, -1.0f); v_muls_64(s3, nwz, -1.0f);
                v_sel_64(nwx, MSK_TMP0, s1, nwx);
                v_sel_64(nwy, MSK_TMP0, s2, nwy);
                v_sel_64(nwz, MSK_TMP0, s3, nwz);
                PipeBarrier<PIPE_V>();

                // --------------------------------------------------------------------------------
                // Slope-scaled 3x3 PCF Shadow Evaluation
                // --------------------------------------------------------------------------------
                const uint64_t sh_vis = OFF_BRDF + 4 * VEC_B;
                if (shadows_active) {
                    const auto lvp = ub_f(OFF_LVP);
                    const uint64_t clip_x = s0, clip_y = s1, clip_z = s2, clip_w = s3;
                    v_dup_64(clip_x, lvp.load(3));
                    v_dup_64(clip_y, lvp.load(7));
                    v_dup_64(clip_z, lvp.load(11));
                    v_dup_64(clip_w, lvp.load(15));
                    PipeBarrier<PIPE_V>();

                    v_axpy_64(clip_x, xwx, lvp.load(0)); v_axpy_64(clip_y, xwx, lvp.load(4));
                    v_axpy_64(clip_z, xwx, lvp.load(8)); v_axpy_64(clip_w, xwx, lvp.load(12));
                    PipeBarrier<PIPE_V>();
                    v_axpy_64(clip_x, xwy, lvp.load(1)); v_axpy_64(clip_y, xwy, lvp.load(5));
                    v_axpy_64(clip_z, xwy, lvp.load(9)); v_axpy_64(clip_w, xwy, lvp.load(13));
                    PipeBarrier<PIPE_V>();
                    v_axpy_64(clip_x, xwz, lvp.load(2)); v_axpy_64(clip_y, xwz, lvp.load(6));
                    v_axpy_64(clip_z, xwz, lvp.load(10)); v_axpy_64(clip_w, xwz, lvp.load(14));
                    PipeBarrier<PIPE_V>();

                    vcmpvs_gt((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(clip_w).ptr(), 1e-4f,
                              (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)0, (uint16_t)0);
                    v_sel_64(s4, MSK_TMP0, clip_w, OFF_ONES);
                    PipeBarrier<PIPE_V>();
                    v_div_64(s5, OFF_ONES, s4);  // inv_w
                    PipeBarrier<PIPE_V>();
                    v_mul_64(clip_x, clip_x, s5);  // sx_f
                    v_mul_64(clip_y, clip_y, s5);  // sy_f
                    PipeBarrier<PIPE_V>();
                    v_clamp_64(clip_x, clip_x, -1e6f, 1e6f);
                    v_clamp_64(clip_y, clip_y, -1e6f, 1e6f);
                    PipeBarrier<PIPE_V>();
                    ResetMask();
                    vconv_f322s32f(ub_i(s4).ptr(), ub_f(clip_x).ptr(), (uint8_t)1, 1, 1, 8, 8);
                    vconv_f322s32f(ub_i(s5).ptr(), ub_f(clip_y).ptr(), (uint8_t)1, 1, 1, 8, 8);
                    PipeBarrier<PIPE_ALL>();

                    const uint64_t w_ok_bits = ub_m(MSK_TMP0).load(0) & hit_bits;
                    const auto ix_ub = ub_i(s4), iy_ub = ub_i(s5);
                    uint64_t in_b_bits = 0ULL;
                    int32_t ix_a[64], iy_a[64];
                    int32_t min_sx = shadow_size, max_sx = -1, min_sy = shadow_size, max_sy = -1;
                    for (int32_t i = 0; i < valid; ++i) {
                        const int32_t ix = ix_ub.load(i), iy = iy_ub.load(i);
                        ix_a[i] = ix; iy_a[i] = iy;
                        if (((w_ok_bits >> i) & 1ULL) && ix >= 1 && ix < shadow_size - 1 && iy >= 1 && iy < shadow_size - 1) {
                            in_b_bits |= (1ULL << i);
                            if (ix - 1 < min_sx) min_sx = ix - 1;
                            if (ix + 1 > max_sx) max_sx = ix + 1;
                            if (iy - 1 < min_sy) min_sy = iy - 1;
                            if (iy + 1 > max_sy) max_sy = iy + 1;
                        }
                    }

                    if (in_b_bits == 0ULL) {
                        v_copy_64(sh_vis, OFF_ONES);
                    } else {
                        set_mask_u64(MSK_SH, in_b_bits);
                        // Slope-scaled bias: eff_bias = shadow_bias * (1 + 2.5 * (1 - clamp(dot(nw, s_lp), 0, 1)))
                        v_muls_64(s0, nwx, s_lp_x);
                        PipeBarrier<PIPE_V>();
                        v_axpy_64(s0, nwy, s_lp_y);
                        PipeBarrier<PIPE_V>();
                        v_axpy_64(s0, nwz, s_lp_z);
                        PipeBarrier<PIPE_V>();
                        v_clamp_64(s0, s0, 0.0f, 1.0f);  // nol_s
                        PipeBarrier<PIPE_V>();
                        v_muls_64(s0, s0, -2.5f * shadow_bias);
                        PipeBarrier<PIPE_V>();
                        v_adds_64(s0, s0, 3.5f * shadow_bias);  // eff_bias
                        PipeBarrier<PIPE_V>();
                        const uint64_t z_cmp = s0;
                        v_sub_64(z_cmp, clip_z, s0);
                        PipeBarrier<PIPE_V>();

                        const int32_t span_x = max_sx - min_sx + 1;
                        const int32_t span_y = max_sy - min_sy + 1;
                        const auto sh_off_ub = ub_u(OFF_TEX_OFF);
                        uint64_t pcf_base_addr = OFF_SHADOW_TILE;
                        int32_t pcf_pitch = 64;

                        if (span_x <= 64 && span_y <= 64) {
                            const bool sh_hit = (sh_w > 0) && (min_sx >= sh_x0) && (max_sx < sh_x0 + sh_w) &&
                                                (min_sy >= sh_y0) && (max_sy < sh_y0 + sh_h);
                            if (!sh_hit) {
                                const int32_t load_w = (shadow_size < 64) ? shadow_size : 64;
                                const int32_t load_h = (shadow_size < 64) ? shadow_size : 64;
                                int32_t nx0 = ((min_sx + max_sx) >> 1) - (load_w >> 1);
                                int32_t ny0 = ((min_sy + max_sy) >> 1) - (load_h >> 1);
                                if (nx0 > min_sx) nx0 = min_sx;
                                if (ny0 > min_sy) ny0 = min_sy;
                                if (nx0 + load_w <= max_sx) nx0 = max_sx - load_w + 1;
                                if (ny0 + load_h <= max_sy) ny0 = max_sy - load_h + 1;
                                if (nx0 < 0) nx0 = 0;
                                if (ny0 < 0) ny0 = 0;
                                if (nx0 + load_w > shadow_size) nx0 = shadow_size - load_w;
                                if (ny0 + load_h > shadow_size) ny0 = shadow_size - load_h;
                                sh_x0 = nx0; sh_y0 = ny0; sh_w = load_w; sh_h = load_h;
                                sh_pitch = (sh_w + 7) & ~7;
                                gm_to_ub_pad(ub_f(OFF_SHADOW_TILE),
                                             shadow_map[(int64_t)sh_y0 * (int64_t)shadow_size + (int64_t)sh_x0],
                                             sh_h, sh_w * 4, (shadow_size - sh_w) * 4, 0);
                            }
                            pcf_pitch = sh_pitch;
                            for (int32_t i = 0; i < valid; ++i) {
                                if ((in_b_bits >> i) & 1ULL) {
                                    sh_off_ub.store(i, (uint32_t)(((iy_a[i] - 1 - sh_y0) * sh_pitch + (ix_a[i] - 1 - sh_x0)) * 4));
                                } else {
                                    sh_off_ub.store(i, 0u);
                                }
                            }
                            for (int32_t i = valid; i < 64; ++i) sh_off_ub.store(i, 0u);
                            PipeBarrier<PIPE_ALL>();
                        } else {
                            // Sparse fallback: burst-load 3x3 patches into OFF_TEX_PATCH (3 rows x 8 floats = 96B per lane)
                            pcf_base_addr = OFF_TEX_PATCH;
                            pcf_pitch = 8;
                            const auto sp = ub_f(OFF_TEX_PATCH);
                            for (int32_t i = 0; i < valid; ++i) {
                                if ((in_b_bits >> i) & 1ULL) {
                                    const int64_t sm_off = (int64_t)(iy_a[i] - 1) * (int64_t)shadow_size + (int64_t)(ix_a[i] - 1);
                                    gm_to_ub_pad(sp[i * 24], shadow_map[sm_off], 3, 12, (shadow_size - 3) * 4, 0);
                                    sh_off_ub.store(i, (uint32_t)(i * 96));
                                } else {
                                    sh_off_ub.store(i, 0u);
                                }
                            }
                            for (int32_t i = valid; i < 64; ++i) sh_off_ub.store(i, 0u);
                            PipeBarrier<PIPE_ALL>();
                        }

                        // Vectorized 9-tap PCF sum
                        const uint64_t lit_sum = s1, t_sm = s2, t_hit = s3;
                        v_dup_64(lit_sum, 0.0f);
                        PipeBarrier<PIPE_V>();
                        for (int32_t dy = 0; dy < 3; ++dy) {
                            for (int32_t dx = 0; dx < 3; ++dx) {
                                const uint64_t tap_b = pcf_base_addr + (uint64_t)((dy * pcf_pitch + dx) * 4);
                                v_gather_64(t_sm, OFF_TEX_OFF, tap_b);
                                PipeBarrier<PIPE_V>();
                                vcmpv_le((__ubuf__ uint8_t*)ub_m(MSK_TMP0).ptr(), ub_f(z_cmp).ptr(), ub_f(t_sm).ptr(),
                                         (uint8_t)1, (uint16_t)0, (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0, (uint16_t)0);
                                v_sel_64(t_hit, MSK_TMP0, OFF_ONES, OFF_ZEROS);
                                PipeBarrier<PIPE_V>();
                                v_add_64(lit_sum, lit_sum, t_hit);
                                PipeBarrier<PIPE_V>();
                            }
                        }
                        v_muls_64(lit_sum, lit_sum, 1.0f / 9.0f);
                        v_sel_64(sh_vis, MSK_SH, lit_sum, OFF_ONES);
                        PipeBarrier<PIPE_V>();
                        // 1.0 - shadow_strength * (1.0 - vis) = (1 - shadow_strength) + shadow_strength * vis
                        v_muls_64(sh_vis, sh_vis, shadow_strength);
                        PipeBarrier<PIPE_V>();
                        v_adds_64(sh_vis, sh_vis, 1.0f - shadow_strength);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    v_copy_64(sh_vis, OFF_ONES);
                }

                // --------------------------------------------------------------------------------
                // PBR Material Terms & GGX Direct Lighting Loop
                // --------------------------------------------------------------------------------
                const uint64_t f0_r  = OFF_F0 + 0 * VEC_B,      f0_g  = OFF_F0 + 1 * VEC_B,      f0_b  = OFF_F0 + 2 * VEC_B;
                const uint64_t da_r  = OFF_DA + 0 * VEC_B,      da_g  = OFF_DA + 1 * VEC_B,      da_b  = OFF_DA + 2 * VEC_B;
                const uint64_t nov   = OFF_BRDF + 0 * VEC_B,    a2    = OFF_BRDF + 1 * VEC_B;
                const uint64_t k_b   = OFF_BRDF + 2 * VEC_B,    vterm = OFF_BRDF + 3 * VEC_B;

                // out = emis + ambient * alb
                v_copy_64(out_r, OFF_EMIS + 0 * VEC_B);
                v_copy_64(out_g, OFF_EMIS + 1 * VEC_B);
                v_copy_64(out_b, OFF_EMIS + 2 * VEC_B);
                PipeBarrier<PIPE_V>();
                v_axpy_64(out_r, OFF_ALB + 0 * VEC_B, amb_r);
                v_axpy_64(out_g, OFF_ALB + 1 * VEC_B, amb_g);
                v_axpy_64(out_b, OFF_ALB + 2 * VEC_B, amb_b);

                // one_m_metal = 1.0 - metal (in s0)
                v_sub_64(s0, OFF_ONES, OFF_METAL);
                PipeBarrier<PIPE_V>();
                // dA = alb * (1 - metal)
                v_mul_64(da_r, OFF_ALB + 0 * VEC_B, s0);
                v_mul_64(da_g, OFF_ALB + 1 * VEC_B, s0);
                v_mul_64(da_b, OFF_ALB + 2 * VEC_B, s0);
                // F0 = 0.08 * spec * (1 - metal) + alb * metal
                v_mul_64(s1, OFF_SPEC, s0);
                PipeBarrier<PIPE_V>();
                v_muls_64(s1, s1, 0.08f);
                PipeBarrier<PIPE_V>();
                v_copy_64(f0_r, s1); v_copy_64(f0_g, s1); v_copy_64(f0_b, s1);
                PipeBarrier<PIPE_V>();
                v_mla_64(f0_r, OFF_ALB + 0 * VEC_B, OFF_METAL);
                v_mla_64(f0_g, OFF_ALB + 1 * VEC_B, OFF_METAL);
                v_mla_64(f0_b, OFF_ALB + 2 * VEC_B, OFF_METAL);

                // NoV, a_, a2, k, v_term
                v_dot3_64(nov, nwx, nwy, nwz, vdx, vdy, vdz);
                v_mul_64(s2, OFF_ROUGH, OFF_ROUGH);  // a_
                PipeBarrier<PIPE_V>();
                v_clamp_64(nov, nov, 1e-6f, 1.0f);
                v_mul_64(a2, s2, s2);                // a2
                // k = (a_ + 2 * rough + 1) / 8
                v_muls_64(s3, OFF_ROUGH, 2.0f);
                PipeBarrier<PIPE_V>();
                v_add_64(s2, s2, s3);
                PipeBarrier<PIPE_V>();
                v_adds_64(s2, s2, 1.0f);
                PipeBarrier<PIPE_V>();
                v_muls_64(k_b, s2, 0.125f);
                PipeBarrier<PIPE_V>();
                // v_term = NoV * (1 - k) + k
                v_sub_64(s0, OFF_ONES, k_b);
                PipeBarrier<PIPE_V>();
                v_mul_64(vterm, nov, s0);
                PipeBarrier<PIPE_V>();
                v_add_64(vterm, vterm, k_b);
                PipeBarrier<PIPE_V>();

                constexpr float INV_PI  = 0.3183098861837907f;
                constexpr float FOUR_PI = 12.566370614359172f;
                constexpr float LN2     = 0.6931471805599453f;
                const auto lights_ub = ub_f(OFF_LIGHTS);

                const uint64_t ldx = OFF_TEX_WORK + 0 * VEC_B, ldy = OFF_TEX_WORK + 1 * VEC_B, ldz = OFF_TEX_WORK + 2 * VEC_B;
                const uint64_t hhx = OFF_TEX_WORK + 3 * VEC_B, hhy = OFF_TEX_WORK + 4 * VEC_B, hhz = OFF_TEX_WORK + 5 * VEC_B;
                const uint64_t nol = OFF_TEX_WORK + 6 * VEC_B, noh = OFF_TEX_WORK + 7 * VEC_B, voh = OFF_TEX_WORK + 8 * VEC_B;
                const uint64_t att = OFF_TEX_WORK + 9 * VEC_B, fr_k = OFF_TEX_WORK + 10 * VEC_B, nom = OFF_TEX_WORK + 11 * VEC_B;

                for (int32_t li = 0; li < n_lights; ++li) {
                    const int32_t row = li * light_stride;
                    const float ex   = lights_ub.load(row + 0);
                    const float ey   = lights_ub.load(row + 1);
                    const float ez   = lights_ub.load(row + 2);
                    const float kind = lights_ub.load(row + 3);
                    const float lpx  = lights_ub.load(row + 4);
                    const float lpy  = lights_ub.load(row + 5);
                    const float lpz  = lights_ub.load(row + 6);

                    if (kind == 0.0f) {
                        v_dup_64(ldx, lpx); v_dup_64(ldy, lpy); v_dup_64(ldz, lpz);
                    } else {
                        point_direction_64(row, xwx, ldx);
                        if (light_stride == 24 && kind == 2.0f) {
                            mujoco_falloff_64(row, ldx, att);
                            v_muls_64(s0, att, lights_ub.load(row + 16));
                            v_muls_64(s1, att, lights_ub.load(row + 17));
                            v_muls_64(s2, att, lights_ub.load(row + 18));
                            PipeBarrier<PIPE_V>();
                            v_mla_64(out_r, OFF_ALB + 0 * VEC_B, s0);
                            v_mla_64(out_g, OFF_ALB + 1 * VEC_B, s1);
                            v_mla_64(out_b, OFF_ALB + 2 * VEC_B, s2);
                        } else {
                            v_div_64(att, OFF_ONES, s1);
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    // Hh = normalize(ld + Vd)
                    v_add_64(hhx, ldx, vdx); v_add_64(hhy, ldy, vdy); v_add_64(hhz, ldz, vdz);
                    PipeBarrier<PIPE_V>();
                    v_norm3_64(hhx, hhy, hhz, s0);
                    PipeBarrier<PIPE_V>();

                    // NoL, NoH, VoH
                    v_dot3_64(nol, nwx, nwy, nwz, ldx, ldy, ldz);
                    v_dot3_64(noh, nwx, nwy, nwz, hhx, hhy, hhz);
                    v_dot3_64(voh, vdx, vdy, vdz, hhx, hhy, hhz);
                    PipeBarrier<PIPE_V>();
                    v_clamp_64(nol, nol, 0.0f, 1.0f);
                    v_clamp_64(noh, noh, 1e-6f, 1.0f);
                    v_clamp_64(voh, voh, 1e-6f, 1.0f);
                    PipeBarrier<PIPE_V>();

                    // fr_k = exp(((-5.55473 * VoH - 6.98316) * VoH) * ln2)
                    v_muls_64(s0, voh, -5.55473f);
                    PipeBarrier<PIPE_V>();
                    v_adds_64(s0, s0, -6.98316f);
                    PipeBarrier<PIPE_V>();
                    v_mul_64(s0, s0, voh);
                    PipeBarrier<PIPE_V>();
                    v_muls_64(s0, s0, LN2);
                    PipeBarrier<PIPE_V>();
                    v_exp_64(fr_k, s0);

                    // n0 = NoH * NoH * (a2 - 1) + 1
                    v_mul_64(s1, noh, noh);
                    v_adds_64(s2, a2, -1.0f);
                    PipeBarrier<PIPE_V>();
                    v_mul_64(s1, s1, s2);
                    PipeBarrier<PIPE_V>();
                    v_adds_64(s1, s1, 1.0f);  // n0
                    PipeBarrier<PIPE_V>();
                    v_mul_64(s1, s1, s1);     // n0^2
                    // l_term = NoL * (1 - k) + k
                    v_sub_64(s3, OFF_ONES, k_b);
                    PipeBarrier<PIPE_V>();
                    v_mul_64(s3, nol, s3);
                    PipeBarrier<PIPE_V>();
                    v_add_64(s3, s3, k_b);
                    PipeBarrier<PIPE_V>();
                    // nom = clamp(four_pi * n0^2 * v_term * l_term, 1e-6, four_pi)
                    v_mul_64(nom, s1, vterm);
                    PipeBarrier<PIPE_V>();
                    v_mul_64(nom, nom, s3);
                    PipeBarrier<PIPE_V>();
                    v_muls_64(nom, nom, FOUR_PI);
                    PipeBarrier<PIPE_V>();
                    v_clamp_64(nom, nom, 1e-6f, FOUR_PI);
                    PipeBarrier<PIPE_V>();

                    // spc_w = (a2 / nom) * NoL [* att], dif_w = NoL * inv_pi [* att]
                    v_div_64(s4, a2, nom);
                    v_muls_64(s5, nol, INV_PI);
                    PipeBarrier<PIPE_V>();
                    v_mul_64(s4, s4, nol);
                    if (kind == 0.0f) {
                        if (shadows_active && li == shadow_light_idx) {
                            PipeBarrier<PIPE_V>();
                            v_mul_64(s4, s4, sh_vis);
                            v_mul_64(s5, s5, sh_vis);
                        }
                    } else {
                        PipeBarrier<PIPE_V>();
                        v_mul_64(s4, s4, att);
                        v_mul_64(s5, s5, att);
                    }
                    PipeBarrier<PIPE_V>();

                    // Fr_c = F0_c + (1 - F0_c) * fr_k; out_c += (dA_c * dif_w + Fr_c * spc_w) * E_c
                    // R
                    v_sub_64(s0, OFF_ONES, f0_r);
                    v_muls_64(s1, s5, ex);
                    PipeBarrier<PIPE_V>();
                    v_mla_64(out_r, da_r, s1);
                    v_mul_64(s0, s0, fr_k);
                    v_muls_64(s2, s4, ex);
                    PipeBarrier<PIPE_V>();
                    v_add_64(s0, f0_r, s0);
                    PipeBarrier<PIPE_V>();
                    v_mla_64(out_r, s0, s2);

                    // G
                    v_sub_64(s0, OFF_ONES, f0_g);
                    v_muls_64(s1, s5, ey);
                    PipeBarrier<PIPE_V>();
                    v_mla_64(out_g, da_g, s1);
                    v_mul_64(s0, s0, fr_k);
                    v_muls_64(s2, s4, ey);
                    PipeBarrier<PIPE_V>();
                    v_add_64(s0, f0_g, s0);
                    PipeBarrier<PIPE_V>();
                    v_mla_64(out_g, s0, s2);

                    // B
                    v_sub_64(s0, OFF_ONES, f0_b);
                    v_muls_64(s1, s5, ez);
                    PipeBarrier<PIPE_V>();
                    v_mla_64(out_b, da_b, s1);
                    v_mul_64(s0, s0, fr_k);
                    v_muls_64(s2, s4, ez);
                    PipeBarrier<PIPE_V>();
                    v_add_64(s0, f0_b, s0);
                    PipeBarrier<PIPE_V>();
                    v_mla_64(out_b, s0, s2);
                    PipeBarrier<PIPE_V>();
                }
            }

            // --------------------------------------------------------------------------------
            // Stage 4: Gamma 1/2.2, Hit Masking, RGB Interleave, Quantize, Output DMA
            // --------------------------------------------------------------------------------
            v_sel_64(out_r, MSK_HIT, out_r, OFF_ZEROS);
            v_sel_64(out_g, MSK_HIT, out_g, OFF_ZEROS);
            v_sel_64(out_b, MSK_HIT, out_b, OFF_ZEROS);
            PipeBarrier<PIPE_V>();

            // Contiguous 192 floats = 3 repeats of 64!
            SetMaskCount();
            SetVectorMask(192);
            vmaxs(ub_f(out_r).ptr(), ub_f(out_r).ptr(), 1e-30f, (uint8_t)3, 1, 1, 8, 8, false, false);
            PipeBarrier<PIPE_V>();
            vmins(ub_f(out_r).ptr(), ub_f(out_r).ptr(), 1.0f, (uint8_t)3, 1, 1, 8, 8, false, false);
            PipeBarrier<PIPE_V>();
            if (modulate) {
                vmul(ub_f(out_r).ptr(), ub_f(out_r).ptr(), ub_f(OFF_C).ptr(), (uint8_t)3, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
            } else {
                vln(ub_f(out_r).ptr(), ub_f(out_r).ptr(), (uint8_t)3, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vmuls(ub_f(out_r).ptr(), ub_f(out_r).ptr(), 0.45454545454545453f, (uint8_t)3, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vexp(ub_f(out_r).ptr(), ub_f(out_r).ptr(), (uint8_t)3, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
            }
            vmuls(ub_f(out_r).ptr(), ub_f(out_r).ptr(), 255.0f, (uint8_t)3, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            ResetMask();

            // Zero misses explicitly so 1e-30^(1/2.2)*255 never leaks
            v_sel_64(out_r, MSK_HIT, out_r, OFF_ZEROS);
            v_sel_64(out_g, MSK_HIT, out_g, OFF_ZEROS);
            v_sel_64(out_b, MSK_HIT, out_b, OFF_ZEROS);
            PipeBarrier<PIPE_V>();

            // Interleave [R64, G64, B64] -> factors[192] (OFF_SCRATCH[0..2])
            const uint64_t factors_addr   = OFF_SCRATCH + 0 * VEC_B;  // 768 B (3 x 256 B)
            const uint64_t quantized_addr = OFF_SCRATCH + 3 * VEC_B;  // 512 B (256 x int16)
            const uint64_t half_addr      = OFF_SCRATCH + 5 * VEC_B;  // 512 B (256 x half)
            const uint64_t packed_addr    = OFF_SCRATCH + 7 * VEC_B;  // 256 B (256 x uint8)
            const uint64_t depth_addr     = OFF_SCRATCH + 8 * VEC_B;  // 256 B (64 x float)
            const uint64_t flags_addr     = OFF_SCRATCH + 9 * VEC_B;  // 32 B
            const uint64_t sflags_addr    = OFF_SCRATCH + 10 * VEC_B; // 32 B

            ResetMask();
            vgather((__ubuf__ uint32_t*)ub_u(factors_addr).ptr(), ub_interleave.ptr(), (uint32_t)out_r, (uint16_t)8, (uint8_t)3);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            SetVectorMask(192);
            vmins(ub_f(factors_addr).ptr(), ub_f(factors_addr).ptr(), 255.0f, (uint8_t)3, 1, 1, 8, 8, false, false);
            PipeBarrier<PIPE_V>();
            vadds(ub_f(factors_addr).ptr(), ub_f(factors_addr).ptr(), 0.5f, (uint8_t)3, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f322s16z(Tensor<int16_t, Position::UB>(quantized_addr).ptr(), ub_f(factors_addr).ptr(), (uint8_t)3, 1, 1, 4, 8);
            PipeBarrier<PIPE_V>();
            vconv_s162f16(Tensor<half, Position::UB>(half_addr).ptr(), Tensor<int16_t, Position::UB>(quantized_addr).ptr(), (uint8_t)2, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f162u8z(Tensor<uint8_t, Position::UB>(packed_addr).ptr(), Tensor<half, Position::UB>(half_addr).ptr(), (uint8_t)2, 1, 1, 4, 8);
            SetMaskNorm();
            ResetMask();

            // depth_out = hit ? zbuf : 0.0f
            v_sel_64(depth_addr, MSK_HIT, OFF_ZBUF, OFF_ZEROS);

            const auto fl  = ub_i(flags_addr);
            const auto sfl = ub_i(sflags_addr);
            fl.store(0, shade_err);
            for (int32_t k = 1; k < 8; ++k) fl.store(k, 0);
            sfl.store(0, sample_err);
            for (int32_t k = 1; k < 8; ++k) sfl.store(k, 0);
            PipeBarrier<PIPE_ALL>();

            ub_to_gm_pad(rgb[view * rgb_pitch + first * 3], Tensor<uint8_t, Position::UB>(packed_addr), 1, valid * 3, 0, 0);
            ub_to_gm_pad(depth_out[view * pixel_pitch + first], ub_f(depth_addr), 1, valid * 4, 0, 0);
            ub_to_gm_pad(shade_status[view * blocks * 8 + group * 8], fl, 1, 32, 0, 0);
            ub_to_gm_pad(sample_status[view * blocks * 8 + group * 8], sfl, 1, 32, 0, 0);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
