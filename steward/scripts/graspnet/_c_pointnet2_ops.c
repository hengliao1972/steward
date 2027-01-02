/* Fast C99 + OpenMP PointNet++ sampling & multi-scale ball query for NVLabs CGN.
 *
 * Matches cgn_nvidia_torch.py pure-PyTorch reference semantics:
 *  - fps_f32: deterministic greedy FPS starting at index 0, first-max tie breaking.
 *  - ball_query_multi_f32: computes squared distances once per (s, n) across all
 *    scales, taking the first ``nsample`` in-order hits <= r^2, padded with the
 *    first hit (or 0 if empty). Early-exits as soon as all scales are full.
 */
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_SCALES 8

void fps_f32(const float* xyz, int B, int N, int npoint, int64_t* out_idx) {
    if (B <= 0 || N <= 0 || npoint <= 0) return;

    #pragma omp parallel for schedule(static) if(B > 1)
    for (int b = 0; b < B; ++b) {
        const float* p = xyz + (size_t)b * (size_t)N * 3;
        int64_t* out = out_idx + (size_t)b * (size_t)npoint;

        float* xs = (float*)malloc((size_t)N * sizeof(float));
        float* ys = (float*)malloc((size_t)N * sizeof(float));
        float* zs = (float*)malloc((size_t)N * sizeof(float));
        float* dist = (float*)malloc((size_t)N * sizeof(float));
        if (!xs || !ys || !zs || !dist) {
            free(xs);
            free(ys);
            free(zs);
            free(dist);
            continue;
        }
        for (int n = 0; n < N; ++n) {
            xs[n] = p[3 * n + 0];
            ys[n] = p[3 * n + 1];
            zs[n] = p[3 * n + 2];
            dist[n] = 1e10f;
        }

        int farthest = 0;
        for (int i = 0; i < npoint; ++i) {
            out[i] = (int64_t)farthest;
            const float cx = xs[farthest];
            const float cy = ys[farthest];
            const float cz = zs[farthest];
            float best_d = -1.0f;
            int best_idx = 0;
            for (int n = 0; n < N; ++n) {
                const float dx = xs[n] - cx;
                const float dy = ys[n] - cy;
                const float dz = zs[n] - cz;
                const float d2 = dx * dx + dy * dy + dz * dz;
                float dn = dist[n];
                if (d2 < dn) {
                    dn = d2;
                    dist[n] = d2;
                }
                if (dn > best_d) {
                    best_d = dn;
                    best_idx = n;
                }
            }
            farthest = best_idx;
        }

        free(xs);
        free(ys);
        free(zs);
        free(dist);
    }
}

void ball_query_multi_f32(
    const float* xyz,
    const float* new_xyz,
    int B,
    int N,
    int S,
    const float* radii,
    const int* nsamples,
    int n_scales,
    const int64_t* out_offsets,
    int64_t* out_flat
) {
    if (B <= 0 || N <= 0 || S <= 0 || n_scales <= 0 || n_scales > MAX_SCALES) return;

    float r2[MAX_SCALES];
    int ks[MAX_SCALES];
    int64_t off[MAX_SCALES];
    for (int sc = 0; sc < n_scales; ++sc) {
        r2[sc] = radii[sc] * radii[sc];
        ks[sc] = nsamples[sc];
        off[sc] = out_offsets[sc];
    }

    for (int b = 0; b < B; ++b) {
        const float* px = xyz + (size_t)b * (size_t)N * 3;
        const float* qx_all = new_xyz + (size_t)b * (size_t)S * 3;

        /* Copy xyz to contiguous SoA once per batch for fast SIMD scans. */
        float* xs = (float*)malloc((size_t)N * sizeof(float));
        float* ys = (float*)malloc((size_t)N * sizeof(float));
        float* zs = (float*)malloc((size_t)N * sizeof(float));
        if (!xs || !ys || !zs) {
            free(xs);
            free(ys);
            free(zs);
            continue;
        }
        for (int n = 0; n < N; ++n) {
            xs[n] = px[3 * n + 0];
            ys[n] = px[3 * n + 1];
            zs[n] = px[3 * n + 2];
        }

        #pragma omp parallel for schedule(static) if(S >= 64)
        for (int s = 0; s < S; ++s) {
            const float qx = qx_all[3 * s + 0];
            const float qy = qx_all[3 * s + 1];
            const float qz = qx_all[3 * s + 2];

            int cnt[MAX_SCALES];
            int64_t first_idx[MAX_SCALES];
            int64_t* dst[MAX_SCALES];
            int remaining = 0;
            float max_r2 = 0.0f;

            for (int sc = 0; sc < n_scales; ++sc) {
                cnt[sc] = 0;
                first_idx[sc] = 0;
                dst[sc] = out_flat + off[sc] + ((size_t)b * (size_t)S + (size_t)s) * (size_t)ks[sc];
                if (ks[sc] > 0) ++remaining;
                if (r2[sc] > max_r2) max_r2 = r2[sc];
            }

            for (int n = 0; n < N; ++n) {
                const float dx = xs[n] - qx;
                const float dy = ys[n] - qy;
                const float dz = zs[n] - qz;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > max_r2) continue;
                for (int sc = 0; sc < n_scales; ++sc) {
                    if (cnt[sc] < ks[sc] && d2 <= r2[sc]) {
                        if (cnt[sc] == 0) first_idx[sc] = (int64_t)n;
                        dst[sc][cnt[sc]] = (int64_t)n;
                        ++cnt[sc];
                        if (cnt[sc] == ks[sc]) --remaining;
                    }
                }
                if (remaining == 0) break;
            }

            for (int sc = 0; sc < n_scales; ++sc) {
                const int64_t pad = first_idx[sc];
                for (int k = cnt[sc]; k < ks[sc]; ++k) {
                    dst[sc][k] = pad;
                }
            }
        }

        free(xs);
        free(ys);
        free(zs);
    }
}
