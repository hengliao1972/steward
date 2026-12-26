// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapted for Steward. Keep the paired host launch ABI in renderer/strip.py.
#include "strip.h"

namespace {
using namespace steward;

constexpr int kTiles = 24;
constexpr int kFaces = 256;
constexpr int kVertices = kFaces * 3;
constexpr int kPlane = kTiles * VEC_N;

__aicore__ inline bool misses(__ubuf__ float* a, __ubuf__ float* b, float sign,
                              float x0, float x1, float y0, float y1) {
    float A=(b[0]-a[0])*sign, B=(a[1]-b[1])*sign;
    return A*(A>0.f?y1:y0)+B*(B>0.f?x1:x0)+(-A*a[1]-B*a[0]) < -.001f;
}

__aicore__ inline void rasterize_tile_triangles_256(
    int32_t tile_tri_cnt,
    __ubuf__ const int32_t* ub_tile_tri_ids,
    __ubuf__ const int32_t* tris,
    __ubuf__ const float* ub_pv_f,
    int32_t px_start,
    int32_t py_start,
    const AscendC::LocalTensor<float>& v_sx,
    const AscendC::LocalTensor<float>& v_sy,
    const AscendC::LocalTensor<float>& best_z,
    const AscendC::LocalTensor<float>& best_r,
    const AscendC::LocalTensor<float>& best_g,
    const AscendC::LocalTensor<float>& best_b,
    VecScratchFile& sf
) {
    if (tile_tri_cnt <= 0) return;

    const float tile_xmin = static_cast<float>(px_start) + 0.5f;
    const float tile_xmax = static_cast<float>(px_start) + 15.5f;
    const float tile_ymin = static_cast<float>(py_start) + 0.5f;
    const float tile_ymax = static_cast<float>(py_start) + 15.5f;

    for (int32_t k = 0; k < tile_tri_cnt; ++k) {
        const auto face = tris + 3 * ub_tile_tri_ids[k];
        auto t = make_shared_tri(load_pv(ub_pv_f, face[0]),
                                 load_pv(ub_pv_f, face[1]),
                                 load_pv(ub_pv_f, face[2]));
        if (t.inv_area == 0.0f) continue;

        float t_xmin = asc_fminf(t.x0, asc_fminf(t.x1, t.x2));
        float t_xmax = asc_fmaxf(t.x0, asc_fmaxf(t.x1, t.x2));
        float t_ymin = asc_fminf(t.y0, asc_fminf(t.y1, t.y2));
        float t_ymax = asc_fmaxf(t.y0, asc_fmaxf(t.y1, t.y2));
        if (t_xmax < tile_xmin || t_xmin > tile_xmax || t_ymax < tile_ymin || t_ymin > tile_ymax) {
            continue;
        }

        int32_t b0 = asc_imax(0, static_cast<int32_t>(asc_floorf(t_ymin - static_cast<float>(py_start))) / 4);
        int32_t b1 = asc_imin(3, static_cast<int32_t>(asc_floorf(t_ymax - static_cast<float>(py_start))) / 4);
        if (b0 > b1) continue;
        const uint32_t off = static_cast<uint32_t>(b0 * 64);
        const uint8_t reps = static_cast<uint8_t>(b1 - b0 + 1);

        const float A0 = t.x2 - t.x1, B0 = -(t.y2 - t.y1), C0 = -A0 * t.y1 - B0 * t.x1;
        const float A1 = t.x0 - t.x2, B1 = -(t.y0 - t.y2), C1 = -A1 * t.y2 - B1 * t.x2;
        const float A2 = t.x1 - t.x0, B2 = -(t.y1 - t.y0), C2 = -A2 * t.y0 - B2 * t.x0;

        auto sx_s = v_sx[off];
        auto sy_s = v_sy[off];
        auto w0 = sf.v[6][off];
        auto w1 = sf.v[7][off];
        auto w2 = sf.v[8][off];
        auto tp = sf.v[9][off];

        AscendC::Muls<float, false>(w0, sy_s, A0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp, sx_s, B0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(w0, w0, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(w0, w0, C0, 64ull, reps, {1, 1, 8, 8});

        AscendC::Muls<float, false>(w1, sy_s, A1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp, sx_s, B1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(w1, w1, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(w1, w1, C1, 64ull, reps, {1, 1, 8, 8});

        AscendC::Muls<float, false>(w2, sy_s, A2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp, sx_s, B2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(w2, w2, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(w2, w2, C2, 64ull, reps, {1, 1, 8, 8});

        auto min_w = sf.v[10][off];
        AscendC::Min<float, false>(min_w, w0, w1, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Min<float, false>(min_w, min_w, w2, 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Muls<float, false>(w0, w0, t.inv_area, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(w1, w1, t.inv_area, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(w2, w2, t.inv_area, 64ull, reps, {1, 1, 8, 8});

        auto iz = sf.v[11][off];
        AscendC::Muls<float, false>(w0, w0, t.z0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(w1, w1, t.z1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(iz, w0, w1, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(w2, w2, t.z2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(iz, iz, w2, 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Maxs<float, false>(tp, iz, 1e-6f, 64ull, reps, {1, 1, 8, 8});
        auto z_cm = sf.v[12][off];
        vec_rcp_nr_var(z_cm, tp, sf.v[13][off], reps);

        AscendC::Duplicate<float, false>(sf.v[13][0], 1e20f, 64ull, 1, 1, 8);
        VCmpBC1_Var(sf, min_w, sf.c_zero_64, AscendC::CMPMODE::GE, reps);
        VSelBC1_Var(sf.v[14][off], z_cm, sf.v[13][0], reps);

        AscendC::Mul<float, false>(w0, w0, z_cm, 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Mul<float, false>(w1, w1, z_cm, 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Mul<float, false>(w2, w2, z_cm, 64ull, reps, {1, 1, 1, 8, 8, 8});
        auto c_r = sf.v[10][off];
        AscendC::Muls<float, false>(c_r, w0, t.r0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp,  w1, t.r1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_r, c_r, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(tp,  w2, t.r2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_r, c_r, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});

        auto c_g = sf.v[11][off];
        AscendC::Muls<float, false>(c_g, w0, t.g0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp,  w1, t.g1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_g, c_g, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(tp,  w2, t.g2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_g, c_g, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});

        auto c_b = sf.v[12][off];
        AscendC::Muls<float, false>(c_b, w0, t.b0, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(tp,  w1, t.b1, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_b, c_b, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(tp,  w2, t.b2, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(c_b, c_b, tp, 64ull, reps, {1, 1, 1, 8, 8, 8});

        VCmpVar(sf, sf.v[14][off], best_z[off], AscendC::CMPMODE::LT, reps);
        VSelVar(best_z[off],       sf.v[14][off], best_z[off], reps);
        VSelVar(best_r[off],       c_r,           best_r[off], reps);
        VSelVar(best_g[off],       c_g,           best_g[off], reps);
        VSelVar(best_b[off],       c_b,           best_b[off], reps);

    }
}
}  // namespace

extern "C" __global__ __aicore__ void k_steward_raster_v3(
    __gm__ uint8_t* descriptor, __gm__ uint8_t* positions, __gm__ uint8_t* normals,
    __gm__ uint8_t* colors, __gm__ uint8_t* links, __gm__ uint8_t* indices,
    __gm__ uint8_t* hierarchy, __gm__ uint8_t* poses, __gm__ uint8_t* cameras,
    __gm__ uint8_t* zeros, __gm__ uint8_t* output, __gm__ uint8_t* stats,
    __gm__ uint8_t* pos2, __gm__ uint8_t* nrm2, __gm__ uint8_t* col2, __gm__ uint8_t* idx2,
    __gm__ uint8_t* nodes2, __gm__ uint8_t* poses2, __gm__ uint8_t* cache, int v1, int v2
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    dcci(static_cast<__gm__ void*>(descriptor),
         static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_OUT));
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vec, strip, projected, tmp, bins;
    pipe.InitBuffer(vec, VEC_SCRATCH_BYTES);
    pipe.InitBuffer(strip, kPlane * 16);
    pipe.InitBuffer(projected, kVertices * 32);
    pipe.InitBuffer(tmp, 5120);
    pipe.InitBuffer(bins, 7680);
    VecScratchFile sf;
    sf.init(vec);
    auto rgbz = strip.Get<float>();
    auto sx = tmp.GetWithOffset<float>(VEC_N, 0);
    auto sy = tmp.GetWithOffset<float>(VEC_N, 1024);

    auto pv = reinterpret_cast<__ubuf__ float*>(projected.Get<uint8_t>().GetPhyAddr());
    auto ids = reinterpret_cast<__ubuf__ int32_t*>(bins.Get<uint8_t>().GetPhyAddr());
    auto visible = ids + kFaces;
    auto spans = visible + kFaces;
    auto clipped = spans + kFaces + 384;
    auto prm = reinterpret_cast<__gm__ const SpatialRTAscendParams*>(descriptor);

    auto counters = reinterpret_cast<__gm__ int32_t*>(stats);
    const int width = prm->W;
    const int tiles = prm->tiles_x;
    const int strips = prm->cams_per_world;
    const int block = AscendC::GetBlockIdx();

    // Each block owns a disjoint permutation slice of the same strip jobs.
    auto plan = reinterpret_cast<__gm__ const int32_t*>(zeros);
    const int end = plan[block+1];
    for (int cursor=plan[block]; cursor<end; ++cursor) {
        const int job=plan[cursor];
        const int64_t clockStart=AscendC::GetSystemCycle();

        const int view = job / (tiles * strips);
        const int py = ((job / strips) % tiles) * 16;
        const int first = (job % strips)*tiles/strips;
        const int last = ((job % strips)+1)*tiles/strips;
        const float half_w = 0.5f * width;
        const auto cam = camera_at(reinterpret_cast<__gm__ const float*>(cameras), view);
        VAdds4(sy, sf.ly_base, static_cast<float>(py));
        for (int tx = first; tx < last; ++tx) {
            const int off = (tx - first) * VEC_N;
            VDup4(rgbz[off], 0.f);
            VDup4(rgbz[kPlane + off], 0.f);
            VDup4(rgbz[2 * kPlane + off], 0.f);
            VDup4(rgbz[3 * kPlane + off], 1e20f);
        }
        const bool second = view >= prm->mode;
        auto nodes = reinterpret_cast<__gm__ const Node*>(second?nodes2:hierarchy);
        auto tris = reinterpret_cast<__gm__ const int32_t*>(second?idx2:indices);
        auto transforms = reinterpret_cast<__gm__ const float*>(second?poses2:poses);
        const int nodeCount=second?prm->V:prm->T;
        int projected_count = 0, covered = 0;
        for (int i = 0; i < nodeCount;) {
            auto n = nodes + i;
            auto tf = transforms + n->link * 7;
            AscFloat3 delta = {tf[0] - cam.eye[0], tf[1] - cam.eye[1], tf[2] - cam.eye[2]};
            AscFloat4 q = {tf[3], tf[4], tf[5], tf[6]};
            AscFloat3 center = {n->x, n->y, n->z};
            AscFloat3 c = f3_add(delta, spatialrt_quat_rotate(q, center));
            const float z = c.x * cam.fwd[0] + c.y * cam.fwd[1] + c.z * cam.fwd[2];
            const float r = n->r;
            const float x = c.x * cam.right[0] + c.y * cam.right[1] + c.z * cam.right[2];
            const float y = -(c.x * cam.up[0] + c.y * cam.up[1] + c.z * cam.up[2]);
            if (z + r <= 1.2f ||
                (z>r && (!intersects(y,z,r,cam.focal,-half_w,half_w) ||
                         !intersects(x,z,r,cam.focal,-half_w,half_w))) ||
                !intersects(y, z, r, cam.focal, py - half_w, py + 16 - half_w) ||
                !intersects(x, z, r, cam.focal, first * 16 - half_w, last * 16 - half_w)) {
                i = n->end;
                continue;
            }
            ++i;
            const int nv = n->vertices;
            if (nv == 0) continue;
            const int base = n->vertex;
            projected_count += n->count;

            AscendC::GlobalTensor<float> in;
            in.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cache)+8*((view<prm->mode?size_t(view)*v1:size_t(prm->mode)*v1+size_t(view-prm->mode)*v2)+base));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            AscendC::DataCopy(projected.Get<float>(),in,8*nv);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            // A page has <=128 input triangles. Clip to 12 mm before rasterization.
            // At most 256 output triangles and 256 new vertices. Preserve winding.
            auto source = tris + 3 * n->face;
            auto faces = clipped;
            int nt=0, next=nv;
            if(z-r>1.21f) {
                // Fully in front of the near plane. The last GM page has 8 padding ints.
                nt=n->count;
                AscendC::GlobalTensor<int32_t> srcFaces;
                srcFaces.SetGlobalBuffer(const_cast<__gm__ int32_t*>(source));
                auto localFaces=bins.GetWithOffset<int32_t>(3*kFaces,(3*kFaces+384)*4);
                AscendC::DataCopy(localFaces,srcFaces,((nt*3+7)/8)*8);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            } else for (int t=0; t<n->count; ++t) {
                const int i0=source[3*t], i1=source[3*t+1], i2=source[3*t+2];
                const float nearZ=1.2f;
                const bool ok0=pv[i0*8+3]>=nearZ, ok1=pv[i1*8+3]>=nearZ, ok2=pv[i2*8+3]>=nearZ;
                if (ok0 && ok1 && ok2) {
                    faces[nt*3]=i0; faces[nt*3+1]=i1; faces[nt*3+2]=i2; ++nt;
                    continue;
                }
                if (!ok0 && !ok1 && !ok2) continue;
                int poly[4]; int cnt=0;
                for (int e=0;e<3;++e) {
                    int ia=(e==0?i2:(e==1?i0:i1)), ib=(e==0?i0:(e==1?i1:i2));
                    auto va=pv+8*ia; auto vb=pv+8*ib;
                    float za=va[3], zb=vb[3];
                    if ((za>=nearZ)!=(zb>=nearZ)) {
                        float lambda=(nearZ-za)/(zb-za);
                        auto hit=pv+8*next;
                        for(int k=0;k<2;++k) {
                            float av=(va[k]-half_w)*asc_fmaxf(za,1.f);
                            float bv=(vb[k]-half_w)*asc_fmaxf(zb,1.f);
                            hit[k]=half_w+(av+(bv-av)*lambda)/nearZ;
                        }
                        hit[2]=1.f/nearZ; hit[3]=nearZ;
                        for(int k=4;k<8;++k) hit[k]=va[k]+lambda*(vb[k]-va[k]);
                        poly[cnt++]=next++;
                    }
                    if (zb>=nearZ) poly[cnt++]=ib;
                }
                for(int e=2;e<cnt;++e) {
                    faces[3*nt]=poly[0];faces[3*nt+1]=poly[e-1];faces[3*nt+2]=poly[e];++nt;
                }
            }
            int count = 0, left = last, right = first - 1;
            for (int t = 0; t < nt; ++t) {
                auto a = pv + faces[3*t] * 8;
                auto b = pv + faces[3*t+1] * 8;
                auto d = pv + faces[3*t+2] * 8;

                if (asc_fmaxf(a[1], asc_fmaxf(b[1], d[1])) < py ||
                    asc_fminf(a[1], asc_fminf(b[1], d[1])) >= py + 16) continue;
                const float area = (b[0]-a[0])*(d[1]-a[1]) - (b[1]-a[1])*(d[0]-a[0]);
                if (asc_fabsf(area) < 1e-4f || (prm->S && area > 0.f)) continue;
                float xmin = asc_fminf(a[0], asc_fminf(b[0], d[0]));
                float xmax = asc_fmaxf(a[0], asc_fmaxf(b[0], d[0]));
                if (xmax < first * 16 || xmin >= last * 16) continue;
                // Test the pixel-centre interval before issuing the SIMD rasterizer.
                float ymin=asc_fminf(a[1],asc_fminf(b[1],d[1]));
                float ymax=asc_fmaxf(a[1],asc_fmaxf(b[1],d[1]));
                // Intersect the bounding box with the lattice of sample centres.
                float x0=-asc_floorf(.50001f-xmin)+.5f;
                float x1=asc_floorf(xmax-.49999f)+.5f;
                float y0=asc_fmaxf(py+.5f,-asc_floorf(.50001f-ymin)+.5f);
                float y1=asc_fminf(py+15.5f,asc_floorf(ymax-.49999f)+.5f);
                if(x0>x1 || y0>y1) continue;
                // For thin triangles, test edge support over the possible samples.
                if (x1==x0 || y1==y0) {
                    const float sign=area>0.f?1.f:-1.f;
                    if(misses(a,b,sign,x0,x1,y0,y1) || misses(b,d,sign,x0,x1,y0,y1) ||
                       misses(d,a,sign,x0,x1,y0,y1)) continue;
                }
                int lo = asc_imax(first, static_cast<int>(x0) / 16);
                int hi = asc_imin(last - 1, static_cast<int>(x1) / 16);
                // Skip tiles outside the span of the triangle within these rows.
                if (hi>lo) {
                    // Expand the test rectangle to absorb edge-function roundoff.
                    x0=first*16.f; x1=last*16.f; y0=py; y1=py+16.f;
                    float sign=area>0.f?1.f:-1.f;
                    while(lo<hi) {
                        float edge=16*lo+15.75f;
                        if (!(misses(a,b,sign,x0,edge,y0,y1) || misses(b,d,sign,x0,edge,y0,y1) ||
                              misses(d,a,sign,x0,edge,y0,y1))) break;
                        ++lo;
                    }
                    while(hi>lo) {
                        float edge=16*hi+.25f;
                        if (!(misses(a,b,sign,edge,x1,y0,y1) || misses(b,d,sign,edge,x1,y0,y1) ||
                              misses(d,a,sign,edge,x1,y0,y1))) break;
                        --hi;
                    }
                }
                if (lo>hi) continue;
                left = asc_imin(lo, left);
                right = asc_imax(hi, right);
                visible[count] = t;
                spans[count++] = (lo << 8) | hi;
            }
            covered += count;
            for (int tx = left; tx <= right; ++tx) {
                int length = 0;
                for (int k = 0; k < count; ++k) {
                    const int span = spans[k];
                    if (tx >= (span >> 8) && tx <= (span & 255)) ids[length++] = visible[k];
                }
                if (!length) continue;
                const int off = (tx - first) * VEC_N;
                VAdds4(sx, sf.lx_base, static_cast<float>(tx * 16));
                rasterize_tile_triangles_256(length, ids, faces, pv, tx * 16, py, sx, sy,
                    rgbz[3*kPlane+off], rgbz[off], rgbz[kPlane+off], rgbz[2*kPlane+off], sf);
            }
        }
        // Isolate scalar writes to one 64-byte cache line per worker job.
        counters[16 * job] = static_cast<int32_t>(AscendC::GetSystemCycle()-clockStart);
        counters[16 * job + 1] = projected_count;
        counters[16 * job + 2] = covered;
        for (int tx = first; tx < last; ++tx) {
            const int off = (tx - first) * VEC_N;
            // Native planar FP32 output. Depth stays in cm until the final conversion.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            for (int plane=0;plane<4;++plane) {
                AscendC::GlobalTensor<float> result;
                const size_t addr=((size_t(view)*4+plane)*width+py)*width+tx*16;
                result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output)+addr);
                AscendC::DataCopyParams cp32;
                cp32.blockCount=16;
                cp32.blockLen=2;
                cp32.srcStride=0;
                cp32.dstStride=static_cast<uint16_t>((width-16)/8);
                AscendC::DataCopy(result,rgbz[plane*kPlane+off],cp32);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    dcci(static_cast<__gm__ void*>(stats),
         static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE),
         static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_OUT));
}

extern "C" void spatialrt_batch_v3(
    uint32_t blocks, void* stream, uint8_t* desc, uint8_t* pos, uint8_t* nrm,
    uint8_t* col, uint8_t* links, uint8_t* faces, uint8_t* nodes, uint8_t* tf,
    uint8_t* cameras, uint8_t* zeros, uint8_t* output, uint8_t* stats,
    uint8_t* pos2, uint8_t* nrm2, uint8_t* col2, uint8_t* idx2, uint8_t* nodes2, uint8_t* poses2, uint8_t* cache, int v1, int v2
) {
    k_steward_raster_v3<<<blocks, nullptr, stream>>>(
        desc, pos, nrm, col, links, faces, nodes, tf, cameras, zeros, output, stats, pos2, nrm2, col2, idx2, nodes2, poses2, cache, v1, v2);
}
