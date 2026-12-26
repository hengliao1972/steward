#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void robocasa_batch_clip_project_groups_vec(GM_ADDR chunks_, GM_ADDR chunk_extent_, GM_ADDR faces_, GM_ADDR vertices_, GM_ADDR exempt_, GM_ADDR camera_, GM_ADDR scratch_f_, GM_ADDR scratch_i_, GM_ADDR counts_, int32_t chunk_capacity, int32_t face_capacity, int32_t vertex_count, int32_t attribute_capacity, int32_t scratch_capacity, int32_t group_count, int32_t face_base, int32_t triangle_count, int32_t triangle_base, int32_t attribute_base, int32_t vertex_pitch, int32_t views, int32_t exempt_views, GM_ADDR workspace)
{
    GMTensor<int32_t> chunks((__gm__ int32_t*)chunks_);
    GMTensor<int32_t> chunk_extent((__gm__ int32_t*)chunk_extent_);
    GMTensor<int64_t> faces((__gm__ int64_t*)faces_);
    GMTensor<float> vertices((__gm__ float*)vertices_);
    GMTensor<int8_t> exempt((__gm__ int8_t*)exempt_);
    GMTensor<float> camera((__gm__ float*)camera_);
    GMTensor<float> scratch_f((__gm__ float*)scratch_f_);
    GMTensor<int32_t> scratch_i((__gm__ int32_t*)scratch_i_);
    GMTensor<int32_t> counts((__gm__ int32_t*)counts_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    const int32_t core = GetVecIdx();  // #1
    const int32_t view = ascrip::FloorMod<int32_t>(core, views);  // #2
    const int32_t idiv_1 = core / views;  // #991
    const int32_t idiv_2 = core % views;  // #992
    const int32_t vec_count = GetVecNum();  // #4
    const int32_t sub_1 = ((vec_count + views) - 1) - view;  // #5 #6 #7
    const int32_t idiv_9 = sub_1 / views;  // #999
    const int32_t idiv_10 = sub_1 % views;  // #1000
    const bool idiv_11 = idiv_10 != 0;  // #1001
    const bool idiv_12 = sub_1 < 0;  // #1002
    const bool idiv_14 = idiv_12 != false;  // #1004
    const bool idiv_15 = idiv_11 && idiv_14;  // #1005
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #1006
    const int32_t workers = idiv_9 - idiv_16;  // #8
    const GMTensor<int64_t> face_words = faces;  // #12 #11
    const GMTensor<float> view_5 = scratch_f[(view * (11 * scratch_capacity))];  // #16
    const GMTensor<int32_t> view_6 = scratch_i[(view * (6 * scratch_capacity))];  // #17
    const GMTensor<int32_t> view_7 = counts[(view * (group_count * 8))];  // #18
    const bool cmp = ((exempt_views >> view) & 1) != 0;  // #19 #20 #21
    const Tensor<float, Position::UB> polygon((uint64_t)(0));  // #22
    const Tensor<float, Position::UB> edges((uint64_t)(64));  // #23
    const Tensor<float, Position::UB> projected((uint64_t)(320));  // #24
    const Tensor<int32_t, Position::UB> face_ids((uint64_t)(5952));  // #25
    const Tensor<float, Position::UB> work((uint64_t)(6464));  // #26
    const Tensor<float, Position::UB> ones((uint64_t)(8512));  // #27
    const Tensor<float, Position::UB> stage_f((uint64_t)(9024));  // #28
    const Tensor<int32_t, Position::UB> stage_i((uint64_t)(11840));  // #29
    const Tensor<int32_t, Position::UB> total((uint64_t)(13376));  // #30
    const Tensor<int64_t, Position::UB> face_indices((uint64_t)(13408));  // #31
    const int32_t n_chunks = Min(chunk_extent.load(view * 8), chunk_capacity);  // #33 #34 #35
    const float fx = camera.load(view * 8);  // #37 #38
    const float fy = camera.load((view * 8) + 1);  // #40 #41 #42
    const float cx = camera.load((view * 8) + 2);  // #44 #45 #46
    const float cy = camera.load((view * 8) + 3);  // #48 #49 #50
    const float near = camera.load((view * 8) + 4);  // #52 #53 #54
    const float cull = camera.load((view * 8) + 5);  // #56 #57 #58
    const int32_t width = (int32_t)(camera.load((view * 8) + 6));  // #60 #61 #62 #63
    const int32_t height = (int32_t)(camera.load((view * 8) + 7));  // #65 #66 #67 #68
    SetMaskCount();  // #69
    SetVectorMask(8);  // #69
    vector_dup(total.ptr(), (int32_t)(0), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #69
    SetMaskNorm();  // #69
    ResetMask();  // #69
    SetMaskCount();  // #70
    SetVectorMask(128);  // #70
    vector_dup(ones.ptr(), (float)(1.0f), (uint8_t)(2), (uint16_t)1, 1, (uint8_t)8, 0);  // #70
    SetMaskNorm();  // #70
    ResetMask();  // #70
    SetMaskCount();  // #71
    SetVectorMask(1408);  // #71
    vector_dup(projected.ptr(), (float)(1.0f), (uint8_t)(22), (uint16_t)1, 1, (uint8_t)8, 0);  // #71
    SetMaskNorm();  // #71
    ResetMask();  // #71
    const Tensor<float, Position::UB> view_8 = edges;  // #72
    SetMaskCount();  // #73
    SetVectorMask(48);  // #73
    vector_dup(view_8.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #73
    SetMaskNorm();  // #73
    ResetMask();  // #73
    const Tensor<float, Position::UB> view_9 = edges[48];  // #74
    PipeBarrier<PIPE_V>();  // c220: V-V hazard #75
    SetMaskCount();  // #75
    SetVectorMask(8);  // #75
    vector_dup(view_9.ptr(), (float)(near), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #75
    SetMaskNorm();  // #75
    ResetMask();  // #75
    PipeBarrier<PIPE_ALL>();  // #76
    for (int32_t group = idiv_1; ((workers) > 0 ? group < group_count : group > group_count); group += workers) {  // #961
        const int32_t base = group * 2048;  // #77
        const bool gl8 = (exempt_views & 256) != 0;
        const int32_t chunks_per_group = gl8 && (exempt_views & 512) ? 3 : 16;
        int32_t coverage_status = gl8 ? 1 : 0;
        const int32_t end = Min((group + 1) * chunks_per_group, n_chunks);  // #78 #79 #80
        const int32_t mul_11 = group * chunks_per_group;  // #83
        int32_t emitted_5_state = 0;  // #828
        int32_t used_6_state = 0;  // #829
        for (int32_t item = mul_11; item < end; item += 1) {  // #957
            const int32_t emitted_carry = (int32_t)(emitted_5_state);  // #830
            const int32_t used_carry = (int32_t)(used_6_state);  // #831
            const int32_t face_start = chunks.load((view * chunk_capacity) + item) * 64;  // #85 #86 #87 #88
            const int32_t face_end = Min(face_start + 64, triangle_count);  // #89 #90
            const int32_t face_count = face_end - face_start;  // #91
            if (face_count > 0) {  // #92 #102
                const int32_t first = 3 * (face_base + face_start);  // #93 #94
                const int32_t length = 3 * face_count;  // #95
                const Tensor<int64_t, Position::UB> view_10 = face_indices;  // #96
                const int32_t sub_2 = (first + length) - first;  // #97 #98
                const GMTensor<int64_t> view_11 = faces[first];  // #99
                gm_to_ub_pad(view_10, view_11, 1, sub_2 * 8, 0, 0);  // #962 #100
                PipeBarrier<PIPE_ALL>();  // #101
            }
            int32_t candidates_6_state = 0;  // #832
            for (int32_t lane = 0; lane < face_count; lane += 1) {  // #888
                const int32_t candidates_carry = (int32_t)(candidates_6_state);  // #833
                const int32_t face = face_start + lane;  // #104
                const int32_t index = 3 * lane;  // #105
                const int64_t load_4 = face_indices.load(index);  // #107
                const float load_5 = vertices.load((view * vertex_pitch) + (load_4 * 3LL));  // #109 #110 #111 #112
                const float load_6 = vertices.load((view * vertex_pitch) + ((load_4 * 3LL) + 1LL));  // #114 #115 #116 #117 #118
                const float load_7 = vertices.load((view * vertex_pitch) + ((load_4 * 3LL) + 2LL));  // #120 #121 #122 #123 #124
                const int64_t load_8 = face_indices.load(index + 1);  // #125 #127
                const float load_9 = vertices.load((view * vertex_pitch) + (load_8 * 3LL));  // #129 #130 #131 #132
                const float load_10 = vertices.load((view * vertex_pitch) + ((load_8 * 3LL) + 1LL));  // #134 #135 #136 #137 #138
                const float load_11 = vertices.load((view * vertex_pitch) + ((load_8 * 3LL) + 2LL));  // #140 #141 #142 #143 #144
                const int64_t load_12 = face_indices.load(index + 2);  // #145 #147
                const float load_13 = vertices.load((view * vertex_pitch) + (load_12 * 3LL));  // #149 #150 #151 #152
                const float load_14 = vertices.load((view * vertex_pitch) + ((load_12 * 3LL) + 1LL));  // #154 #155 #156 #157 #158
                const float load_15 = vertices.load((view * vertex_pitch) + ((load_12 * 3LL) + 2LL));  // #160 #161 #162 #163 #164
                const bool cmp_2 = load_7 >= near;  // #165
                const bool cmp_3 = load_11 >= near;  // #166
                const bool cmp_4 = load_15 >= near;  // #167
                bool choice_1_state = false;  // #834
                if (cmp_2) {  // #173
                    bool choice_state = false;  // #835
                    if (cmp_3) {  // #170
                        choice_state = cmp_4;  // #836
                    } else {
                        choice_state = false;  // #837
                    }
                    choice_1_state = (bool)(choice_state);  // #838 #839
                } else {
                    choice_1_state = false;  // #840
                }
                const bool choice_1 = (bool)(choice_1_state);  // #841
                int32_t candidates_5_state = 0;  // #842
                if (choice_1) {  // #439
                    projected.store(candidates_carry, (float)(load_5));  // #175
                    projected.store(128 + candidates_carry, (float)(load_6));  // #177 #178
                    projected.store(256 + candidates_carry, (float)(load_9));  // #180 #181
                    projected.store(384 + candidates_carry, (float)(load_10));  // #183 #184
                    projected.store(512 + candidates_carry, (float)(load_13));  // #186 #187
                    projected.store(640 + candidates_carry, (float)(load_14));  // #189 #190
                    projected.store(768 + candidates_carry, (float)(load_7));  // #192 #193
                    projected.store(896 + candidates_carry, (float)(load_11));  // #195 #196
                    projected.store(1024 + candidates_carry, (float)(load_15));  // #198 #199
                    face_ids.store(candidates_carry, (int32_t)(face));  // #201
                    candidates_5_state = candidates_carry + 1;  // #202 #843
                } else {
                    bool choice_3_state = false;  // #844
                    if (cmp_2) {  // #208
                        choice_3_state = true;  // #845
                    } else {
                        bool choice_2_state = false;  // #846
                        if (cmp_3) {  // #205
                            choice_2_state = true;  // #847
                        } else {
                            choice_2_state = cmp_4;  // #848
                        }
                        choice_3_state = (bool)(choice_2_state);  // #849 #850
                    }
                    const bool choice_3 = (bool)(choice_3_state);  // #851
                    int32_t candidates_4_state = 0;  // #852
                    if (choice_3) {  // #436
                        edges.store(0, (float)(load_5));  // #210
                        edges.store(8, (float)(load_6));  // #212
                        edges.store(16, (float)(load_7));  // #214
                        edges.store(24, (float)(load_9));  // #216
                        edges.store(32, (float)(load_10));  // #218
                        edges.store(40, (float)(load_11));  // #220
                        edges.store(1, (float)(load_9));  // #222
                        edges.store(9, (float)(load_10));  // #224
                        edges.store(17, (float)(load_11));  // #226
                        edges.store(25, (float)(load_13));  // #228
                        edges.store(33, (float)(load_14));  // #230
                        edges.store(41, (float)(load_15));  // #232
                        edges.store(2, (float)(load_13));  // #234
                        edges.store(10, (float)(load_14));  // #236
                        edges.store(18, (float)(load_15));  // #238
                        edges.store(26, (float)(load_5));  // #240
                        edges.store(34, (float)(load_6));  // #242
                        edges.store(42, (float)(load_7));  // #244
                        PipeBarrier<PIPE_ALL>();  // #245
                        const Tensor<float, Position::UB> view_12 = edges;  // #246
                        const Tensor<float, Position::UB> view_13 = edges[8];  // #247
                        const Tensor<float, Position::UB> view_14 = edges[16];  // #248
                        const Tensor<float, Position::UB> view_15 = edges[24];  // #249
                        const Tensor<float, Position::UB> view_16 = edges[32];  // #250
                        const Tensor<float, Position::UB> view_17 = edges[40];  // #251
                        const Tensor<float, Position::UB> t = edges[56];  // #252
                        const Tensor<float, Position::UB> view_18 = edges[48];  // #253
                        SetMaskCount();  // #254
                        SetVectorMask(8);  // #254
                        vsub(t.ptr(), view_18.ptr(), view_14.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #254
                        SetMaskNorm();  // #254
                        ResetMask();  // #254
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #255
                        SetMaskCount();  // #255
                        SetVectorMask(8);  // #255
                        vsub(view_15.ptr(), view_15.ptr(), view_12.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #255
                        SetMaskNorm();  // #255
                        ResetMask();  // #255
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #256
                        SetMaskCount();  // #256
                        SetVectorMask(8);  // #256
                        vsub(view_16.ptr(), view_16.ptr(), view_13.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #256
                        SetMaskNorm();  // #256
                        ResetMask();  // #256
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #257
                        SetMaskCount();  // #257
                        SetVectorMask(8);  // #257
                        vsub(view_17.ptr(), view_17.ptr(), view_14.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #257
                        SetMaskNorm();  // #257
                        ResetMask();  // #257
                        PipeBarrier<PIPE_V>();  // #258
                        SetMaskCount();  // #259
                        SetVectorMask(8);  // #259
                        vdiv(t.ptr(), t.ptr(), view_17.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #259
                        SetMaskNorm();  // #259
                        ResetMask();  // #259
                        PipeBarrier<PIPE_V>();  // #260
                        SetMaskCount();  // #261
                        SetVectorMask(8);  // #261
                        vmul(view_15.ptr(), t.ptr(), view_15.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #261
                        SetMaskNorm();  // #261
                        ResetMask();  // #261
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #262
                        SetMaskCount();  // #262
                        SetVectorMask(8);  // #262
                        vmul(view_16.ptr(), t.ptr(), view_16.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #262
                        SetMaskNorm();  // #262
                        ResetMask();  // #262
                        PipeBarrier<PIPE_V>();  // #263
                        SetMaskCount();  // #264
                        SetVectorMask(8);  // #264
                        vadd(view_15.ptr(), view_12.ptr(), view_15.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #264
                        SetMaskNorm();  // #264
                        ResetMask();  // #264
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #265
                        SetMaskCount();  // #265
                        SetVectorMask(8);  // #265
                        vadd(view_16.ptr(), view_13.ptr(), view_16.ptr(), (uint8_t)(1), (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #265
                        SetMaskNorm();  // #265
                        ResetMask();  // #265
                        PipeBarrier<PIPE_ALL>();  // #266
                        int32_t corners_2_state = 0;  // #853
                        if (cmp_2) {  // #282
                            polygon.store(0, (float)(load_5));  // #270
                            polygon.store(1, (float)(load_6));  // #274
                            polygon.store(2, (float)(load_7));  // #278
                            corners_2_state = 1;  // #854
                        } else {
                            corners_2_state = 0;  // #855
                        }
                        const int32_t corners_2 = (int32_t)(corners_2_state);  // #856
                        const bool cmp_5 = cmp_2 != cmp_3;  // #283
                        int32_t corners_4_state = 0;  // #857
                        if (cmp_5) {  // #302
                            const float x_at_near = edges.load(24);  // #285
                            const float y_at_near = edges.load(32);  // #287
                            const int32_t mul_34 = corners_2 * 3;  // #289
                            polygon.store(mul_34, (float)(x_at_near));  // #290
                            polygon.store(mul_34 + 1, (float)(y_at_near));  // #293 #294
                            polygon.store(mul_34 + 2, (float)(near));  // #297 #298
                            corners_4_state = corners_2 + 1;  // #299 #858
                        } else {
                            corners_4_state = corners_2;  // #859
                        }
                        const int32_t corners_4 = (int32_t)(corners_4_state);  // #860
                        int32_t corners_6_state = 0;  // #861
                        if (cmp_3) {  // #317
                            const int32_t mul_37 = corners_4 * 3;  // #304
                            polygon.store(mul_37, (float)(load_9));  // #305
                            polygon.store(mul_37 + 1, (float)(load_10));  // #308 #309
                            polygon.store(mul_37 + 2, (float)(load_11));  // #312 #313
                            corners_6_state = corners_4 + 1;  // #314 #862
                        } else {
                            corners_6_state = corners_4;  // #863
                        }
                        const int32_t corners_6 = (int32_t)(corners_6_state);  // #864
                        const bool cmp_6 = cmp_3 != cmp_4;  // #318
                        int32_t corners_8_state = 0;  // #865
                        if (cmp_6) {  // #337
                            const float x_at_near_1 = edges.load(25);  // #320
                            const float y_at_near_1 = edges.load(33);  // #322
                            const int32_t mul_40 = corners_6 * 3;  // #324
                            polygon.store(mul_40, (float)(x_at_near_1));  // #325
                            polygon.store(mul_40 + 1, (float)(y_at_near_1));  // #328 #329
                            polygon.store(mul_40 + 2, (float)(near));  // #332 #333
                            corners_8_state = corners_6 + 1;  // #334 #866
                        } else {
                            corners_8_state = corners_6;  // #867
                        }
                        const int32_t corners_8 = (int32_t)(corners_8_state);  // #868
                        int32_t corners_10_state = 0;  // #869
                        if (cmp_4) {  // #352
                            const int32_t mul_43 = corners_8 * 3;  // #339
                            polygon.store(mul_43, (float)(load_13));  // #340
                            polygon.store(mul_43 + 1, (float)(load_14));  // #343 #344
                            polygon.store(mul_43 + 2, (float)(load_15));  // #347 #348
                            corners_10_state = corners_8 + 1;  // #349 #870
                        } else {
                            corners_10_state = corners_8;  // #871
                        }
                        const int32_t corners_10 = (int32_t)(corners_10_state);  // #872
                        const bool cmp_7 = cmp_4 != cmp_2;  // #353
                        int32_t corners_12_state = 0;  // #873
                        if (cmp_7) {  // #372
                            const float x_at_near_2 = edges.load(26);  // #355
                            const float y_at_near_2 = edges.load(34);  // #357
                            const int32_t mul_46 = corners_10 * 3;  // #359
                            polygon.store(mul_46, (float)(x_at_near_2));  // #360
                            polygon.store(mul_46 + 1, (float)(y_at_near_2));  // #363 #364
                            polygon.store(mul_46 + 2, (float)(near));  // #367 #368
                            corners_12_state = corners_10 + 1;  // #369 #874
                        } else {
                            corners_12_state = corners_10;  // #875
                        }
                        const int32_t corners_12 = (int32_t)(corners_12_state);  // #876
                        const int32_t sub_3 = corners_12 + -1;  // #373
                        int32_t candidates_3_state = candidates_carry;  // #877
                        for (int32_t fan = 1; fan < sub_3; fan += 1) {  // #880
                            const int32_t candidates_carry_1 = (int32_t)(candidates_3_state);  // #878
                            const float load_17 = polygon.load(1);  // #377
                            const float load_18 = polygon.load(2);  // #379
                            const float load_19 = polygon.load(fan * 3);  // #381 #382
                            const float load_20 = polygon.load((fan * 3) + 1);  // #384 #385 #386
                            const float load_21 = polygon.load((fan * 3) + 2);  // #388 #389 #390
                            const int32_t add_52 = fan + 1;  // #391
                            const float load_22 = polygon.load(add_52 * 3);  // #393 #394
                            const float load_23 = polygon.load((add_52 * 3) + 1);  // #396 #397 #398
                            const float load_24 = polygon.load((add_52 * 3) + 2);  // #400 #401 #402
                            projected.store(candidates_carry_1, (float)(polygon.load(0)));  // #375 #404
                            projected.store(128 + candidates_carry_1, (float)(load_17));  // #406 #407
                            projected.store(256 + candidates_carry_1, (float)(load_19));  // #409 #410
                            projected.store(384 + candidates_carry_1, (float)(load_20));  // #412 #413
                            projected.store(512 + candidates_carry_1, (float)(load_22));  // #415 #416
                            projected.store(640 + candidates_carry_1, (float)(load_23));  // #418 #419
                            projected.store(768 + candidates_carry_1, (float)(load_18));  // #421 #422
                            projected.store(896 + candidates_carry_1, (float)(load_21));  // #424 #425
                            projected.store(1024 + candidates_carry_1, (float)(load_24));  // #427 #428
                            face_ids.store(candidates_carry_1, (int32_t)(face));  // #430
                            candidates_3_state = candidates_carry_1 + 1;  // #431 #879
                        }
                        candidates_4_state = (int32_t)(candidates_3_state);  // #881 #882
                    } else {
                        candidates_4_state = candidates_carry;  // #883
                    }
                    candidates_5_state = (int32_t)(candidates_4_state);  // #884 #885
                }
                candidates_6_state = (int32_t)(candidates_5_state);  // #886 #887
            }
            const int32_t candidates_6 = (int32_t)(candidates_6_state);  // #889
            const bool cmp_8 = candidates_6 > 0;  // #442
            int32_t emitted_4_state = 0;  // #890
            int32_t used_5_state = 0;  // #891
            if (cmp_8) {  // #727
                PipeBarrier<PIPE_ALL>();  // #443
                const Tensor<float, Position::UB> u = projected;  // #444
                const Tensor<float, Position::UB> v = projected[128];  // #445
                SetMaskCount();  // #446
                SetVectorMask(128);  // #446
                vmuls(u.ptr(), u.ptr(), (float)(fx), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #446
                SetMaskNorm();  // #446
                ResetMask();  // #446
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #447
                SetMaskCount();  // #447
                SetVectorMask(128);  // #447
                vmuls(v.ptr(), v.ptr(), (float)(fy), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #447
                SetMaskNorm();  // #447
                ResetMask();  // #447
                const Tensor<float, Position::UB> u_1 = projected[256];  // #448
                const Tensor<float, Position::UB> v_1 = projected[384];  // #449
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #450
                SetMaskCount();  // #450
                SetVectorMask(128);  // #450
                vmuls(u_1.ptr(), u_1.ptr(), (float)(fx), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #450
                SetMaskNorm();  // #450
                ResetMask();  // #450
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #451
                SetMaskCount();  // #451
                SetVectorMask(128);  // #451
                vmuls(v_1.ptr(), v_1.ptr(), (float)(fy), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #451
                SetMaskNorm();  // #451
                ResetMask();  // #451
                const Tensor<float, Position::UB> u_2 = projected[512];  // #452
                const Tensor<float, Position::UB> v_2 = projected[640];  // #453
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #454
                SetMaskCount();  // #454
                SetVectorMask(128);  // #454
                vmuls(u_2.ptr(), u_2.ptr(), (float)(fx), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #454
                SetMaskNorm();  // #454
                ResetMask();  // #454
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #455
                SetMaskCount();  // #455
                SetVectorMask(128);  // #455
                vmuls(v_2.ptr(), v_2.ptr(), (float)(fy), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #455
                SetMaskNorm();  // #455
                ResetMask();  // #455
                PipeBarrier<PIPE_V>();  // #456
                const Tensor<float, Position::UB> u_3 = projected;  // #457
                const Tensor<float, Position::UB> v_3 = projected[128];  // #458
                const Tensor<float, Position::UB> z = projected[768];  // #459
                SetMaskCount();  // #460
                SetVectorMask(128);  // #460
                vdiv(u_3.ptr(), u_3.ptr(), z.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #460
                SetMaskNorm();  // #460
                ResetMask();  // #460
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #461
                SetMaskCount();  // #461
                SetVectorMask(128);  // #461
                vdiv(v_3.ptr(), v_3.ptr(), z.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #461
                SetMaskNorm();  // #461
                ResetMask();  // #461
                const Tensor<float, Position::UB> u_4 = projected[256];  // #462
                const Tensor<float, Position::UB> v_4 = projected[384];  // #463
                const Tensor<float, Position::UB> z_1 = projected[896];  // #464
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #465
                SetMaskCount();  // #465
                SetVectorMask(128);  // #465
                vdiv(u_4.ptr(), u_4.ptr(), z_1.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #465
                SetMaskNorm();  // #465
                ResetMask();  // #465
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #466
                SetMaskCount();  // #466
                SetVectorMask(128);  // #466
                vdiv(v_4.ptr(), v_4.ptr(), z_1.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #466
                SetMaskNorm();  // #466
                ResetMask();  // #466
                const Tensor<float, Position::UB> u_5 = projected[512];  // #467
                const Tensor<float, Position::UB> v_5 = projected[640];  // #468
                const Tensor<float, Position::UB> z_2 = projected[1024];  // #469
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #470
                SetMaskCount();  // #470
                SetVectorMask(128);  // #470
                vdiv(u_5.ptr(), u_5.ptr(), z_2.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #470
                SetMaskNorm();  // #470
                ResetMask();  // #470
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #471
                SetMaskCount();  // #471
                SetVectorMask(128);  // #471
                vdiv(v_5.ptr(), v_5.ptr(), z_2.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #471
                SetMaskNorm();  // #471
                ResetMask();  // #471
                PipeBarrier<PIPE_V>();  // #472
                const Tensor<float, Position::UB> u_6 = projected;  // #473
                const Tensor<float, Position::UB> v_6 = projected[128];  // #474
                SetMaskCount();  // #475
                SetVectorMask(128);  // #475
                vadds(u_6.ptr(), u_6.ptr(), (float)(cx), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #475
                SetMaskNorm();  // #475
                ResetMask();  // #475
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #476
                SetMaskCount();  // #476
                SetVectorMask(128);  // #476
                vadds(v_6.ptr(), v_6.ptr(), (float)(cy), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #476
                SetMaskNorm();  // #476
                ResetMask();  // #476
                const Tensor<float, Position::UB> u_7 = projected[256];  // #477
                const Tensor<float, Position::UB> v_7 = projected[384];  // #478
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #479
                SetMaskCount();  // #479
                SetVectorMask(128);  // #479
                vadds(u_7.ptr(), u_7.ptr(), (float)(cx), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #479
                SetMaskNorm();  // #479
                ResetMask();  // #479
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #480
                SetMaskCount();  // #480
                SetVectorMask(128);  // #480
                vadds(v_7.ptr(), v_7.ptr(), (float)(cy), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #480
                SetMaskNorm();  // #480
                ResetMask();  // #480
                const Tensor<float, Position::UB> u_8 = projected[512];  // #481
                const Tensor<float, Position::UB> v_8 = projected[640];  // #482
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #483
                SetMaskCount();  // #483
                SetVectorMask(128);  // #483
                vadds(u_8.ptr(), u_8.ptr(), (float)(cx), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #483
                SetMaskNorm();  // #483
                ResetMask();  // #483
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #484
                SetMaskCount();  // #484
                SetVectorMask(128);  // #484
                vadds(v_8.ptr(), v_8.ptr(), (float)(cy), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #484
                SetMaskNorm();  // #484
                ResetMask();  // #484
                PipeBarrier<PIPE_V>();  // #485
                const Tensor<float, Position::UB> slope((uint64_t)(16384));
                if (gl8) {
                    SetMaskCount(); SetVectorMask(256);
                    vsub(slope[0].ptr(), projected[256].ptr(), projected[0].ptr(), (uint8_t)(4), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(256);
                    vsub(slope[256].ptr(), projected[512].ptr(), projected[0].ptr(), (uint8_t)(4), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vdiv(slope[512].ptr(), ones.ptr(), projected[768].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vdiv(slope[640].ptr(), ones.ptr(), projected[896].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vdiv(slope[768].ptr(), ones.ptr(), projected[1024].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vsub(slope[640].ptr(), slope[640].ptr(), slope[512].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vsub(slope[768].ptr(), slope[768].ptr(), slope[512].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[896].ptr(), slope[0].ptr(), slope[384].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[1280].ptr(), slope[256].ptr(), slope[128].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vsub(slope[896].ptr(), slope[896].ptr(), slope[1280].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[1024].ptr(), slope[896].ptr(), slope[896].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmaxs(slope[1024].ptr(), slope[1024].ptr(), (float)(1e-12f), (uint8_t)(2), 1, 1, 8, 8, false, false);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vdiv(slope[896].ptr(), slope[896].ptr(), slope[1024].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[1024].ptr(), slope[640].ptr(), slope[384].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[1280].ptr(), slope[768].ptr(), slope[128].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vsub(slope[1024].ptr(), slope[1024].ptr(), slope[1280].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[1152].ptr(), slope[0].ptr(), slope[768].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[1280].ptr(), slope[256].ptr(), slope[640].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vsub(slope[1152].ptr(), slope[1152].ptr(), slope[1280].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[1024].ptr(), slope[1024].ptr(), slope[896].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[1152].ptr(), slope[1152].ptr(), slope[896].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(768);
                    vadds(slope[1408].ptr(), projected[0].ptr(), (float)(49152.0), (uint8_t)(12), 1, 1, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(768);
                    vadds(slope[1408].ptr(), slope[1408].ptr(), (float)(-49152.0), (uint8_t)(12), 1, 1, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(768);
                    vsub(slope[0].ptr(), slope[1408].ptr(), projected[0].ptr(), (uint8_t)(12), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[768].ptr(), slope[0].ptr(), slope[1024].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[896].ptr(), slope[128].ptr(), slope[1152].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vadd(slope[768].ptr(), slope[768].ptr(), slope[896].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[768].ptr(), slope[768].ptr(), projected[768].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmaxs(slope[768].ptr(), slope[768].ptr(), (float)(-0.05), (uint8_t)(2), 1, 1, 8, 8, false, false);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmins(slope[768].ptr(), slope[768].ptr(), (float)(0.05), (uint8_t)(2), 1, 1, 8, 8, false, false);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vadds(slope[768].ptr(), slope[768].ptr(), (float)(1.0), (uint8_t)(2), 1, 1, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vdiv(projected[768].ptr(), projected[768].ptr(), slope[768].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[768].ptr(), slope[256].ptr(), slope[1024].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[896].ptr(), slope[384].ptr(), slope[1152].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vadd(slope[768].ptr(), slope[768].ptr(), slope[896].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[768].ptr(), slope[768].ptr(), projected[896].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmaxs(slope[768].ptr(), slope[768].ptr(), (float)(-0.05), (uint8_t)(2), 1, 1, 8, 8, false, false);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmins(slope[768].ptr(), slope[768].ptr(), (float)(0.05), (uint8_t)(2), 1, 1, 8, 8, false, false);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vadds(slope[768].ptr(), slope[768].ptr(), (float)(1.0), (uint8_t)(2), 1, 1, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vdiv(projected[896].ptr(), projected[896].ptr(), slope[768].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[768].ptr(), slope[512].ptr(), slope[1024].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[896].ptr(), slope[640].ptr(), slope[1152].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vadd(slope[768].ptr(), slope[768].ptr(), slope[896].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmul(slope[768].ptr(), slope[768].ptr(), projected[1024].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmaxs(slope[768].ptr(), slope[768].ptr(), (float)(-0.05), (uint8_t)(2), 1, 1, 8, 8, false, false);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vmins(slope[768].ptr(), slope[768].ptr(), (float)(0.05), (uint8_t)(2), 1, 1, 8, 8, false, false);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vadds(slope[768].ptr(), slope[768].ptr(), (float)(1.0), (uint8_t)(2), 1, 1, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(128);
                    vdiv(projected[1024].ptr(), projected[1024].ptr(), slope[768].ptr(), (uint8_t)(2), 1, 1, 1, 8, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                    SetMaskCount(); SetVectorMask(768);
                    vadds(projected[0].ptr(), slope[1408].ptr(), (float)(0.0), (uint8_t)(12), 1, 1, 8, 8);
                    SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();
                }
                const Tensor<float, Position::UB> view_19 = work;  // #486
                const Tensor<float, Position::UB> view_20 = work[128];  // #487
                const Tensor<float, Position::UB> view_21 = work[256];  // #488
                const Tensor<float, Position::UB> view_22 = work[384];  // #489
                const Tensor<float, Position::UB> area = projected[1152];  // #490
                const Tensor<float, Position::UB> view_23 = projected[256];  // #491
                const Tensor<float, Position::UB> view_24 = projected;  // #492
                SetMaskCount();  // #493
                SetVectorMask(128);  // #493
                vsub(view_19.ptr(), view_23.ptr(), view_24.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #493
                SetMaskNorm();  // #493
                ResetMask();  // #493
                const Tensor<float, Position::UB> view_25 = projected[640];  // #494
                const Tensor<float, Position::UB> view_26 = projected[128];  // #495
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #496
                SetMaskCount();  // #496
                SetVectorMask(128);  // #496
                vsub(view_20.ptr(), view_25.ptr(), view_26.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #496
                SetMaskNorm();  // #496
                ResetMask();  // #496
                const Tensor<float, Position::UB> view_27 = projected[512];  // #497
                const Tensor<float, Position::UB> view_28 = projected;  // #498
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #499
                SetMaskCount();  // #499
                SetVectorMask(128);  // #499
                vsub(view_21.ptr(), view_27.ptr(), view_28.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #499
                SetMaskNorm();  // #499
                ResetMask();  // #499
                const Tensor<float, Position::UB> view_29 = projected[384];  // #500
                const Tensor<float, Position::UB> view_30 = projected[128];  // #501
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #502
                SetMaskCount();  // #502
                SetVectorMask(128);  // #502
                vsub(view_22.ptr(), view_29.ptr(), view_30.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #502
                SetMaskNorm();  // #502
                ResetMask();  // #502
                PipeBarrier<PIPE_V>();  // #503
                SetMaskCount();  // #504
                SetVectorMask(128);  // #504
                vmul(area.ptr(), view_19.ptr(), view_20.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #504
                SetMaskNorm();  // #504
                ResetMask();  // #504
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #505
                SetMaskCount();  // #505
                SetVectorMask(128);  // #505
                vmul(view_21.ptr(), view_21.ptr(), view_22.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #505
                SetMaskNorm();  // #505
                ResetMask();  // #505
                PipeBarrier<PIPE_V>();  // #506
                SetMaskCount();  // #507
                SetVectorMask(128);  // #507
                vsub(area.ptr(), area.ptr(), view_21.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #507
                SetMaskNorm();  // #507
                ResetMask();  // #507
                PipeBarrier<PIPE_V>();  // #508
                const Tensor<float, Position::UB> view_31 = projected[1280];  // #509
                const Tensor<float, Position::UB> view_32 = ones;  // #510
                SetMaskCount();  // #511
                SetVectorMask(128);  // #511
                vdiv(view_31.ptr(), view_32.ptr(), area.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #511
                SetMaskNorm();  // #511
                ResetMask();  // #511
                PipeBarrier<PIPE_ALL>();  // #512
                int32_t emitted_3_state = emitted_carry;  // #892
                int32_t used_4_state = used_carry;  // #893
                for (int32_t candidate = 0; candidate < candidates_6; candidate += 1) {  // #946
                    const int32_t emitted_carry_1 = (int32_t)(emitted_3_state);  // #894
                    const int32_t used_carry_1 = (int32_t)(used_4_state);  // #895
                    const int32_t face_1 = face_ids.load(candidate);  // #514
                    const int32_t add_63 = attribute_base + face_1;  // #515
                    const int32_t add_64 = triangle_base + face_1;  // #516
                    const float ua = projected.load(candidate);  // #518
                    const float va = projected.load(128 + candidate);  // #520 #521
                    const float ub = projected.load(256 + candidate);  // #523 #524
                    const float vb = projected.load(384 + candidate);  // #526 #527
                    const float ud = projected.load(512 + candidate);  // #529 #530
                    const float vd = projected.load(640 + candidate);  // #532 #533
                    const float area_1 = projected.load(1152 + candidate);  // #535 #536
                    const float x = max((float)(0.0f), (float)(min((float)(min((float)(ua), (float)(min((float)(ub), (float)(ud)))) - 0.5f), (float)((float)(width)))));  // #537 #538 #539 #540 #541 #542
                    const int32_t rounded = (int32_t)(x);  // #543
                    const bool cmp_9 = (float)(rounded) < x;  // #544 #545
                    int32_t xmin_state = 0;  // #896
                    if (cmp_9) {  // #549
                        xmin_state = rounded + 1;  // #546 #897
                    } else {
                        xmin_state = rounded;  // #898
                    }
                    const int32_t xmin = (int32_t)(xmin_state);  // #899
                    const float x_1 = min((float)((float)(width - 1)), (float)(max((float)(max((float)(ua), (float)(max((float)(ub), (float)(ud)))) - 0.5f), (float)(-1.0f))));  // #552 #553 #550 #551 #554 #555 #556
                    const int32_t rounded_2 = (int32_t)(x_1);  // #557
                    const bool cmp_10 = (float)(rounded_2) > x_1;  // #558 #559
                    int32_t xmax_state = 0;  // #900
                    if (cmp_10) {  // #563
                        xmax_state = rounded_2 - 1;  // #560 #901
                    } else {
                        xmax_state = rounded_2;  // #902
                    }
                    const int32_t xmax = (int32_t)(xmax_state);  // #903
                    const float x_2 = max((float)(0.0f), (float)(min((float)(min((float)(va), (float)(min((float)(vb), (float)(vd)))) - 0.5f), (float)((float)(height)))));  // #564 #565 #566 #567 #568 #569
                    const int32_t rounded_4 = (int32_t)(x_2);  // #570
                    const bool cmp_11 = (float)(rounded_4) < x_2;  // #571 #572
                    int32_t ymin_state = 0;  // #904
                    if (cmp_11) {  // #576
                        ymin_state = rounded_4 + 1;  // #573 #905
                    } else {
                        ymin_state = rounded_4;  // #906
                    }
                    const int32_t ymin = (int32_t)(ymin_state);  // #907
                    const float x_3 = min((float)((float)(height - 1)), (float)(max((float)(max((float)(va), (float)(max((float)(vb), (float)(vd)))) - 0.5f), (float)(-1.0f))));  // #579 #580 #577 #578 #581 #582 #583
                    const int32_t rounded_6 = (int32_t)(x_3);  // #584
                    const bool cmp_12 = (float)(rounded_6) > x_3;  // #585 #586
                    int32_t ymax_state = 0;  // #908
                    if (cmp_12) {  // #590
                        ymax_state = rounded_6 - 1;  // #587 #909
                    } else {
                        ymax_state = rounded_6;  // #910
                    }
                    const int32_t ymax = (int32_t)(ymax_state);  // #911
                    const bool cmp_13 = area_1 != 0.0f;  // #591
                    bool live_state = false;  // #912
                    if (cmp_13) {  // #599
                        const bool cmp_14 = xmin <= xmax;  // #592
                        bool choice_4_state = false;  // #913
                        if (cmp_14) {  // #596
                            choice_4_state = ymin <= ymax;  // #593 #914
                        } else {
                            choice_4_state = cmp_14;  // #915
                        }
                        live_state = (bool)(choice_4_state);  // #916 #917
                    } else {
                        live_state = cmp_13;  // #918
                    }
                    const bool live = (bool)(live_state);  // #919
                    bool choice_5_state = false;  // #920
                    if (live) {  // #604
                        choice_5_state = (area_1 * cull) > 0.0f;  // #600 #601 #921
                    } else {
                        choice_5_state = false;  // #922
                    }
                    const bool choice_5 = (bool)(choice_5_state);  // #923
                    bool live_2_state = false;  // #924
                    if (choice_5) {  // #613
                        bool live_1_state = false;  // #925
                        if (cmp) {  // #610
                            live_1_state = exempt.load(add_63) != (int8_t)(0);  // #606 #607 #926
                        } else {
                            live_1_state = cmp;  // #927
                        }
                        live_2_state = (bool)(live_1_state);  // #928 #929
                    } else {
                        live_2_state = live;  // #930
                    }
                    const bool live_2 = (bool)(live_2_state);  // #931
                    if (!live_2) continue;
                    const Tensor<float, Position::UB> poly((uint64_t)(28672));
                    const bool clip_needed = gl8 && (ua < 0 || ub < 0 || ud < 0 || va < 0 || vb < 0 || vd < 0 ||
                                                     ua > width || ub > width || ud > width ||
                                                     va > height || vb > height || vd > height);
                    int size = 3;
                    if (clip_needed) {
                        const float gx = slope.load(1024 + candidate), gy = slope.load(1152 + candidate);
                        for (int j = 0; j < 3; ++j) {
                            const int z = candidate + 256 * j;
                            const float dx = slope.load(z), dy = slope.load(z + 128);
                            poly.store(3 * j, projected.load(z) - dx);
                            poly.store(3 * j + 1, projected.load(z + 128) - dy);
                            const float rho = 1.f / projected.load(768 + candidate + 128 * j);
                            const float correction = gx * dx + gy * dy;
                            poly.store(3 * j + 2, max(rho * .94f, min(rho - correction, rho * 1.06f)));
                        }
                        // Ping-pong two arrays of (x, y, 1/z). Each half-plane adds at most one vertex.
                        for (int side = 0; side < 4 && size >= 3; ++side) {
                            const int read = (side & 1) * 32, dst = 32 - read;
                            const int axis = side / 2;
                            const float edge = (side & 1) ? (axis == 0 ? float(width) : float(height)) : 0.f;
                            int n = 0;
                            for (int j = 0; j < size; ++j) {
                                const int i = read + 3 * j, k = read + 3 * (j + 1 == size ? 0 : j + 1);
                                const float p = poly.load(i + axis), q = poly.load(k + axis);
                                const bool pin = (side & 1) ? p <= edge : p >= edge;
                                const bool qin = (side & 1) ? q <= edge : q >= edge;
                                if (pin) {
                                    for (int h = 0; h < 3; ++h) poly.store(dst + 3 * n + h, poly.load(i + h));
                                    ++n;
                                }
                                if (pin != qin && p != edge && q != edge) {
                                    const int from = pin ? i : k, to = pin ? k : i;
                                    const float t = (edge - poly.load(from + axis)) / (poly.load(to + axis) - poly.load(from + axis));
                                    for (int h = 0; h < 3; ++h) {
                                        const float v = poly.load(from + h);
                                        poly.store(dst + 3 * n + h, h == axis ? edge : v + t * (poly.load(to + h) - v));
                                    }
                                    ++n;
                                }
                            }
                            size = n;
                        }
                        if (size < 3) continue;
                        for (int j = 0; j < size; ++j) {
                            const float px = poly.load(3 * j), py = poly.load(3 * j + 1);
                            const float qx = float(int(px * 256.f + .5f)) / 256.f;
                            const float qy = float(int(py * 256.f + .5f)) / 256.f;
                            const float rho = poly.load(3 * j + 2);
                            const float qz = rho + gx * (qx - px) + gy * (qy - py);
                            poly.store(3 * j + 2, max(rho * .95f, min(qz, rho * 1.05f)));
                            poly.store(3 * j, qx);
                            poly.store(3 * j + 1, qy);
                        }
                    }
                    for (int fan = 1; fan < size - 1; ++fan) {
                        const int32_t used_carry_1 = used_4_state, emitted_carry_1 = emitted_3_state;
                        if (emitted_carry_1 + used_carry_1 >= 2048) {
                            // The host discards this pass and retries with at most three chunks per group.
                            coverage_status = -1;
                            break;
                        }
                        if (!clip_needed) {  // #700
                            const float value = projected.load(candidate);  // #615
                            stage_f.store(used_carry_1, (float)(value));  // #617
                            const float value_1 = projected.load(128 + candidate);  // #619 #620
                            stage_f.store(64 + used_carry_1, (float)(value_1));  // #622 #623
                            const float value_2 = projected.load(256 + candidate);  // #625 #626
                            stage_f.store(128 + used_carry_1, (float)(value_2));  // #628 #629
                            const float value_3 = projected.load(384 + candidate);  // #631 #632
                            stage_f.store(192 + used_carry_1, (float)(value_3));  // #634 #635
                            const float value_4 = projected.load(512 + candidate);  // #637 #638
                            stage_f.store(256 + used_carry_1, (float)(value_4));  // #640 #641
                            const float value_5 = projected.load(640 + candidate);  // #643 #644
                            stage_f.store(320 + used_carry_1, (float)(value_5));  // #646 #647
                            const float value_6 = projected.load(768 + candidate);  // #649 #650
                            stage_f.store(384 + used_carry_1, (float)(value_6));  // #652 #653
                            const float value_7 = projected.load(896 + candidate);  // #655 #656
                            stage_f.store(448 + used_carry_1, (float)(value_7));  // #658 #659
                            const float value_8 = projected.load(1024 + candidate);  // #661 #662
                            stage_f.store(512 + used_carry_1, (float)(value_8));  // #664 #665
                            const float value_9 = projected.load(1152 + candidate);  // #667 #668
                            stage_f.store(576 + used_carry_1, (float)(value_9));  // #670 #671
                            const float value_10 = projected.load(1280 + candidate);  // #673 #674
                            stage_f.store(640 + used_carry_1, (float)(value_10));  // #676 #677
                        } else {
                            const float x0 = poly.load(0), y0 = poly.load(1);
                            const float x1 = poly.load(3 * fan), y1 = poly.load(3 * fan + 1);
                            const float x2 = poly.load(3 * fan + 3), y2 = poly.load(3 * fan + 4);
                            const float det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
                            if (det * area_1 <= 0.f) continue;
                            for (int j = 0; j < 3; ++j) {
                                const int idx = j == 0 ? 0 : 3 * (fan + j - 1);
                                stage_f.store(128 * j + used_carry_1, poly.load(idx));
                                stage_f.store(128 * j + 64 + used_carry_1, poly.load(idx + 1));
                                stage_f.store(384 + 64 * j + used_carry_1, 1.f / poly.load(idx + 2));
                            }
                            stage_f.store(576 + used_carry_1, det);
                            stage_f.store(640 + used_carry_1, 1.f / det);
                        }
                        stage_i.store(used_carry_1, (int32_t)(add_64));  // #683
                        stage_i.store(64 + used_carry_1, (int32_t)(0));  // #685 #687
                        stage_i.store(128 + used_carry_1, (int32_t)(xmin));  // #689 #690
                        stage_i.store(192 + used_carry_1, (int32_t)(ymin));  // #692 #693
                        stage_i.store(256 + used_carry_1, (int32_t)((xmax - xmin) + 1));  // #695 #678 #679 #696
                        stage_i.store(320 + used_carry_1, (int32_t)((ymax - ymin) + 1));  // #698 #680 #681 #699
                        const int32_t used_1 = used_carry_1 + 1;  // #705
                        const bool cmp_18 = used_1 == 64;  // #706
                        int32_t emitted_2_state = 0;  // #936
                        int32_t used_3_state = 0;  // #937
                        if (cmp_18) {  // #722
                            const int32_t add_98 = base + emitted_carry_1;  // #707
                            PipeBarrier<PIPE_ALL>();  // #708
                            const GMTensor<float> view_33 = scratch_f[((view * (11 * scratch_capacity)) + add_98)];  // #711
                            const int32_t sub_18 = (scratch_capacity * 4) - 256;  // #966 #967
                            ub_to_gm_pad(view_33, stage_f, 11, 256, 0, sub_18);  // #712
                            const GMTensor<int32_t> view_34 = scratch_i[((view * (6 * scratch_capacity)) + add_98)];  // #715
                            ub_to_gm_pad(view_34, stage_i, 6, 256, 0, sub_18);  // #716
                            PipeBarrier<PIPE_ALL>();  // #717
                            emitted_2_state = emitted_carry_1 + 64;  // #718 #938
                            used_3_state = 0;  // #939
                        } else {
                            emitted_2_state = emitted_carry_1;  // #940
                            used_3_state = used_1;  // #941
                        }
                        const int32_t emitted_2 = (int32_t)(emitted_2_state);  // #942
                        const int32_t used_3 = (int32_t)(used_3_state);  // #943
                        emitted_3_state = emitted_2;  // #944
                        used_4_state = used_3;  // #945
                    }
                }
                const int32_t emitted_3 = (int32_t)(emitted_3_state);  // #947
                const int32_t used_4 = (int32_t)(used_4_state);  // #948
                emitted_4_state = emitted_3;  // #949
                used_5_state = used_4;  // #950
            } else {
                emitted_4_state = emitted_carry;  // #951
                used_5_state = used_carry;  // #952
            }
            const int32_t emitted_4 = (int32_t)(emitted_4_state);  // #953
            const int32_t used_5 = (int32_t)(used_5_state);  // #954
            emitted_5_state = emitted_4;  // #955
            used_6_state = used_5;  // #956
        }
        const int32_t emitted_5 = (int32_t)(emitted_5_state);  // #958
        const int32_t used_6 = (int32_t)(used_6_state);  // #959
        if (used_6 > 0) {  // #730 #815
            const int32_t length_1 = ((used_6 + 7) >> 3) << 3;  // #731 #732 #733
            for (int32_t lane_1 = used_6; lane_1 < length_1; lane_1 += 1) {  // #960
                stage_f.store(lane_1, (float)(0.0f));  // #735 #736
                const int32_t add_102 = 64 + lane_1;  // #738
                stage_f.store(add_102, (float)(0.0f));  // #739 #740
                const int32_t add_103 = 128 + lane_1;  // #742
                stage_f.store(add_103, (float)(0.0f));  // #743 #744
                const int32_t add_104 = 192 + lane_1;  // #746
                stage_f.store(add_104, (float)(0.0f));  // #747 #748
                const int32_t add_105 = 256 + lane_1;  // #750
                stage_f.store(add_105, (float)(0.0f));  // #751 #752
                const int32_t add_106 = 320 + lane_1;  // #754
                stage_f.store(add_106, (float)(0.0f));  // #755 #756
                stage_f.store(384 + lane_1, (float)(0.0f));  // #758 #759 #760
                stage_f.store(448 + lane_1, (float)(0.0f));  // #762 #763 #764
                stage_f.store(512 + lane_1, (float)(0.0f));  // #766 #767 #768
                stage_f.store(576 + lane_1, (float)(0.0f));  // #770 #771 #772
                stage_f.store(640 + lane_1, (float)(0.0f));  // #774 #775 #776
                stage_i.store(lane_1, (int32_t)(0));  // #779
                stage_i.store(add_102, (int32_t)(0));  // #783
                stage_i.store(add_103, (int32_t)(0));  // #787
                stage_i.store(add_104, (int32_t)(0));  // #791
                stage_i.store(add_105, (int32_t)(0));  // #795
                stage_i.store(add_106, (int32_t)(0));  // #799
            }
            const int32_t add_117 = base + emitted_5;  // #802
            PipeBarrier<PIPE_ALL>();  // #803
            const GMTensor<float> view_35 = scratch_f[((view * (11 * scratch_capacity)) + add_117)];  // #806
            const Tensor<float, Position::UB> view_36 = stage_f;  // #807
            const int32_t mul_61 = length_1 * 4;  // #978
            const int32_t sub_24 = (scratch_capacity * 4) - mul_61;  // #980 #981
            const int32_t sub_25 = 64 - length_1;  // #982
            const int32_t idiv_17 = sub_25 / 8;  // #1007
            const int32_t idiv_18 = sub_25 % 8;  // #1008
            const bool idiv_19 = idiv_18 != 0;  // #1009
            const bool idiv_20 = sub_25 < 0;  // #1010
            const bool idiv_22 = idiv_20 != false;  // #1012
            const bool idiv_23 = idiv_19 && idiv_22;  // #1013
            const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #1014
            const int32_t div_3 = idiv_17 - idiv_24;  // #983
            ub_to_gm_pad(view_35, view_36, 11, mul_61, div_3, sub_24);  // #808
            const GMTensor<int32_t> view_37 = scratch_i[((view * (6 * scratch_capacity)) + add_117)];  // #811
            const Tensor<int32_t, Position::UB> view_38 = stage_i;  // #812
            ub_to_gm_pad(view_37, view_38, 6, mul_61, div_3, sub_24);  // #813
            PipeBarrier<PIPE_ALL>();  // #814
        }
        total.store(1, coverage_status);
        total.store(0, (int32_t)(emitted_5 + used_6));  // #816 #818
        PipeBarrier<PIPE_ALL>();  // #819
        const GMTensor<int32_t> view_39 = counts[((view * (group_count * 8)) + (group * 8))];  // #822
        ub_to_gm_pad(view_39, total, 1, 32, 0, 0);  // #823
        PipeBarrier<PIPE_ALL>();  // #824
    }
    return;  // #827
}
