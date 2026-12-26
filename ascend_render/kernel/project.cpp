// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapted for Steward. Keep the paired host launch ABI in renderer/strip.py.
#include "strip.h"

namespace {
using namespace steward;

__aicore__ inline void project_page(int V,int W,const SpatialRTAscendCam& cam,
    __gm__ float* packed,float material,__gm__ const float* tf,
    AscendC::LocalTensor<float> input, AscendC::LocalTensor<float> output,
    AscendC::LocalTensor<uint32_t> lut,VecScratchFile& sf) {
    AscendC::GlobalTensor<float> source;
    source.SetGlobalBuffer(packed);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    AscendC::DataCopy(input,source,6*V);
    const bool textured=material<0;
    const float qx=tf[3],qy=tf[4],qz=tf[5],qw=tf[6];
    const float xx=qx*(2*qx),yy=qy*(2*qy),zz=qz*(2*qz);
    const float xy=qx*(2*qy),xz=qx*(2*qz),yz=qy*(2*qz);
    const float wx=qw*(2*qx),wy=qw*(2*qy),wz=qw*(2*qz);
    const float half_W=.5f*W,half_H=half_W,focal=cam.focal;
    const float fx=cam.fwd[0],fy=cam.fwd[1],fz=cam.fwd[2];
    const float rx=cam.right[0],ry=cam.right[1],rz=cam.right[2];
    const float ux=cam.up[0],uy=cam.up[1],uz=cam.up[2];
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
    for (int v0=0;v0<V;v0+=256) {
        const int n=asc_imin(V-v0,256);
        const uint8_t reps=n/64;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        auto dst=reinterpret_cast<__ubuf__ float*>(sf.v[0].GetPhyAddr());
        auto src=reinterpret_cast<__ubuf__ float*>(input.GetPhyAddr())+v0*6;
        const float m00 = 1.f - (yy + zz), m01 = xy - wz, m02 = xz + wy;
        const float m10 = xy + wz, m11 = 1.f - (xx + zz), m12 = yz - wx;
        const float m20 = xz - wy, m21 = yz + wx, m22 = 1.f - (xx + yy);
        const float x=tf[0],y=tf[1],z=tf[2];
        for(int j=0;j<n;++j) {
            const float vx=src[j],vy=src[j+n],vz=src[j+2*n];
            dst[j]=(x+m00*vx+m01*vy+m02*vz)-cam.eye[0];
            dst[j+256]=(y+m10*vx+m11*vy+m12*vz)-cam.eye[1];
            dst[j+512]=(z+m20*vx+m21*vy+m22*vz)-cam.eye[2];
            if(!textured) {
                float a=src[j+3*n],b=src[j+4*n],c=src[j+5*n];
                dst[j+768]=m00*a+m01*b+m02*c;
                dst[j+1024]=m10*a+m11*b+m12*c;
                dst[j+1280]=m20*a+m21*b+m22*c;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        if(textured) {
            for(int i=0;i<3;++i) AscendC::Adds(sf.v[i+3],input[v0*6+(3+i)*n],0.f,n);
        }
        const auto& rel_x = sf.v[0];
        const auto& rel_y = sf.v[1];
        const auto& rel_z = sf.v[2];
        const auto& wn_x  = sf.v[3];
        const auto& wn_y  = sf.v[4];
        const auto& wn_z  = sf.v[5];

        if (!textured) {
            AscendC::Mul<float, false>(sf.v[12], wn_x, wn_x, 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Mul<float, false>(sf.v[13], wn_y, wn_y, 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Mul<float, false>(sf.v[13], wn_z, wn_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Add<float, false>(sf.v[12], sf.v[12], sf.v[13], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Maxs<float, false>(sf.v[12], sf.v[12], 1e-12f, 64ull, reps, {1, 1, 8, 8});
            vec_rsqrt_nr_var(sf.v[14], sf.v[12], sf.v[13], reps);
            AscendC::Mul<float, false>(wn_x, wn_x, sf.v[14], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Mul<float, false>(wn_y, wn_y, sf.v[14], 64ull, reps, {1, 1, 1, 8, 8, 8});
            AscendC::Mul<float, false>(wn_z, wn_z, sf.v[14], 64ull, reps, {1, 1, 1, 8, 8, 8});
        }
        // Camera projection: z_cm -> sf.v[10], inv_z -> sf.v[11]
        const auto& z_cm  = sf.v[10];
        const auto& inv_z = sf.v[11];
        AscendC::Muls<float, false>(z_cm, rel_x, fx, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_y, fy, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(z_cm, z_cm, sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_z, fz, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(z_cm, z_cm, sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});

        AscendC::Maxs<float, false>(sf.v[12], z_cm, 1.0f, 64ull, reps, {1, 1, 8, 8});
        vec_rcp_nr_var(inv_z, sf.v[12], sf.v[13], reps);

        // sx -> sf.v[14], sy -> sf.v[15]
        AscendC::Muls<float, false>(sf.v[14], rel_x, rx, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_y, ry, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[14], sf.v[14], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_z, rz, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[14], sf.v[14], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[14], sf.v[14], focal, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mul<float, false>(sf.v[14], sf.v[14], inv_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(sf.v[14], sf.v[14], half_W, 64ull, reps, {1, 1, 8, 8});

        AscendC::Muls<float, false>(sf.v[15], rel_x, ux, 64ull, reps, {1, 1, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_y, uy, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[15], sf.v[15], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[12], rel_z, uz, 64ull, reps, {1, 1, 8, 8});
        AscendC::Add<float, false>(sf.v[15], sf.v[15], sf.v[12], 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Muls<float, false>(sf.v[15], sf.v[15], -focal, 64ull, reps, {1, 1, 8, 8});
        AscendC::Mul<float, false>(sf.v[15], sf.v[15], inv_z, 64ull, reps, {1, 1, 1, 8, 8, 8});
        AscendC::Adds<float, false>(sf.v[15], sf.v[15], half_H, 64ull, reps, {1, 1, 8, 8});

        if(!textured) AscendC::Adds(sf.v[3],sf.v[3],4.f*material,n);
        AscendC::Gather(output[8*v0],sf.v[0],lut,0u,8*n);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void k_steward_project(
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> vec, projected, packed, lut;
    pipe.InitBuffer(vec,VEC_SCRATCH_BYTES);
    pipe.InitBuffer(projected,384*32);
    pipe.InitBuffer(packed,384*6*4);
    pipe.InitBuffer(lut,256*8*4);
    VecScratchFile sf;
    sf.init(vec);
    auto tmp=projected.Get<float>();
    auto map=lut.Get<uint32_t>();
    AscendC::GlobalTensor<uint32_t> gmMap;
    gmMap.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(links));
    AscendC::DataCopy(map,gmMap,256*8);
    auto prm=reinterpret_cast<__gm__ const SpatialRTAscendParams*>(descriptor);
    const int width=prm->W;
    const float half_w=width*0.5f;
    for (int view=0;view<prm->N_cams;view++) {
        const auto cam = camera_at(reinterpret_cast<__gm__ const float*>(cameras), view);
        const bool second = view >= prm->mode;
        auto nodes = reinterpret_cast<__gm__ const Node*>(second?nodes2:hierarchy);
        auto transforms = reinterpret_cast<__gm__ const float*>(second?poses2:poses);
        auto vertexPos = reinterpret_cast<__gm__ const float*>(second?pos2:positions);
        auto vertexCol = reinterpret_cast<__gm__ const float*>(second?col2:colors);
        const int nodeCount=second?prm->V:prm->T;

        for(int j=AscendC::GetBlockIdx();j<nodeCount;j+=AscendC::GetBlockNum()) {
            auto n=nodes+j;
            const int nv=n->vertices;
            if (!nv) continue;
            const int base=n->vertex;
            auto tf = transforms + n->link * 7;
            AscFloat3 delta = {tf[0] - cam.eye[0], tf[1] - cam.eye[1], tf[2] - cam.eye[2]};
            AscFloat4 q = {tf[3], tf[4], tf[5], tf[6]};
            AscFloat3 center = {n->x, n->y, n->z};
            AscFloat3 c = f3_add(delta, spatialrt_quat_rotate(q, center));
            const float z = c.x * cam.fwd[0] + c.y * cam.fwd[1] + c.z * cam.fwd[2];
            const float r = n->r;

            if (z+r<=1.2f) continue;
            if (z>r) {
                const float x = c.x * cam.right[0] + c.y * cam.right[1] + c.z * cam.right[2];
                const float y = -(c.x * cam.up[0] + c.y * cam.up[1] + c.z * cam.up[2]);
                if(!intersects(y,z,r,cam.focal,-half_w,half_w) ||
                   !intersects(x,z,r,cam.focal,-half_w,half_w)) continue;
            }
            project_page(nv,width,cam,const_cast<__gm__ float*>(vertexPos)+6*base,
                         vertexCol[base],tf,packed.Get<float>(),tmp,map,sf);

            AscendC::GlobalTensor<float> out;
            out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cache)+8*((view<prm->mode?size_t(view)*v1:size_t(prm->mode)*v1+size_t(view-prm->mode)*v2)+base));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(out,tmp,8*nv);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" void spatialrt_project_v3(
    uint32_t blocks, void* stream, uint8_t* desc, uint8_t* pos, uint8_t* nrm,
    uint8_t* col, uint8_t* links, uint8_t* faces, uint8_t* nodes, uint8_t* tf,
    uint8_t* cameras, uint8_t* zeros, uint8_t* output, uint8_t* stats,
    uint8_t* pos2, uint8_t* nrm2, uint8_t* col2, uint8_t* idx2, uint8_t* nodes2, uint8_t* poses2, uint8_t* cache, int v1, int v2
) {
    k_steward_project<<<blocks, nullptr, stream>>>(
        desc, pos, nrm, col, links, faces, nodes, tf, cameras, zeros, output, stats, pos2, nrm2, col2, idx2, nodes2, poses2, cache, v1, v2);
}
