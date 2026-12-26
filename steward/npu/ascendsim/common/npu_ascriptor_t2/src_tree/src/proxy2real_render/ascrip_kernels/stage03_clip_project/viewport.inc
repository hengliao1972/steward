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
    // WRITE_PROJECTED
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
