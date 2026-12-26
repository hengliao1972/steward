"""Near-plane clipping and FP32 slot production.

The project exporter adds the optional viewport pass after vector projection,
before slot emission. Bits 8 and 9 of exempt_views request GL8 and small groups.
"""

import ascriptor.a2 as a

from ..batch_dsl import view_worker
from ..layout import CHUNK_SIZE as FACE_CHUNK_SIZE, PROJECT_GROUP_CAPACITY, PROJECT_GROUP_CHUNKS


TRANSFER_SLOTS = 64
CHUNK_SLOTS = 2 * FACE_CHUNK_SIZE


@a.func
def _vertex(vertices, index):
    return (a.load_scalar(vertices, index=(index, 0)),
            a.load_scalar(vertices, index=(index, 1)),
            a.load_scalar(vertices, index=(index, 2)))


@a.func
def _store_vertex(polygon, index, x, y, z):
    a.store_scalar(polygon, x, index=(index, 0))
    a.store_scalar(polygon, y, index=(index, 1))
    a.store_scalar(polygon, z, index=(index, 2))


@a.func
def _ceil_pixel(value, size):
    x = a.Max(0.0, a.Min(value - 0.5, a.cvt(size, a.f32)))
    rounded = a.cvt(x, a.i32)
    if a.cvt(rounded, a.f32) < x:
        rounded = rounded + 1
    return rounded


@a.func
def _floor_pixel(value, size):
    x = a.Min(a.cvt(size - 1, a.f32), a.Max(value - 0.5, -1.0))
    rounded = a.cvt(x, a.i32)
    if a.cvt(rounded, a.f32) > x:
        rounded = rounded - 1
    return rounded


@a.func
def _clip_polygon(points, flags, near, edges, polygon):
    for edge in a.unroll(3):
        px, py, pz = points[edge]
        qx, qy, qz = points[(edge + 1) % 3]
        a.store_scalar(edges, px, index=(0, edge))
        a.store_scalar(edges, py, index=(1, edge))
        a.store_scalar(edges, pz, index=(2, edge))
        a.store_scalar(edges, qx, index=(3, edge))
        a.store_scalar(edges, qy, index=(4, edge))
        a.store_scalar(edges, qz, index=(5, edge))
    a.bar_all()

    px, py, pz = edges[0, :], edges[1, :], edges[2, :]
    dx, dy, dz = edges[3, :], edges[4, :], edges[5, :]
    t = edges[7, :]
    # Follow the separate FP32 Torch operations for p + t * (q - p).
    a.sub(t, edges[6, :], pz, count=8)
    a.sub(dx, dx, px, count=8)
    a.sub(dy, dy, py, count=8)
    a.sub(dz, dz, pz, count=8)
    a.bar_v()
    a.div(t, t, dz, count=8)
    a.bar_v()
    a.mul(dx, t, dx, count=8)
    a.mul(dy, t, dy, count=8)
    a.bar_v()
    a.add(dx, px, dx, count=8)
    a.add(dy, py, dy, count=8)
    a.bar_all()

    corners = a.cvt(0, a.i32)
    for edge in a.unroll(3):
        x, y, z = points[edge]
        if flags[edge]:
            _store_vertex(polygon, corners, x, y, z)
            corners = corners + 1
        if flags[edge] != flags[(edge + 1) % 3]:
            x_at_near = a.load_scalar(edges, index=(3, edge))
            y_at_near = a.load_scalar(edges, index=(4, edge))
            _store_vertex(polygon, corners, x_at_near, y_at_near, near)
            corners = corners + 1
    return corners


@a.func
def _stage_candidate(candidates, face_ids, index, face, p, q, r):
    values = (p[0], p[1], q[0], q[1], r[0], r[1], p[2], q[2], r[2])
    for field in a.unroll(9):
        a.store_scalar(candidates, values[field], index=(field, index))
    a.store_scalar(face_ids, face, index=(0, index))


@a.func
def _project_chunk(slots, work, ones, fx, fy, cx, cy):
    # CANN's vector division matches the v23 Torch NPU divide and reciprocal.
    # Scalar IEEE division can change a pixel-center boundary or a depth bit.
    a.bar_all()
    for corner in a.unroll(3):
        u = slots[2 * corner, :]
        v = slots[2 * corner + 1, :]
        a.muls(u, u, fx, count=CHUNK_SLOTS)
        a.muls(v, v, fy, count=CHUNK_SLOTS)
    a.bar_v()
    for corner in a.unroll(3):
        u = slots[2 * corner, :]
        v = slots[2 * corner + 1, :]
        z = slots[6 + corner, :]
        a.div(u, u, z, count=CHUNK_SLOTS)
        a.div(v, v, z, count=CHUNK_SLOTS)
    a.bar_v()
    for corner in a.unroll(3):
        u = slots[2 * corner, :]
        v = slots[2 * corner + 1, :]
        a.adds(u, u, cx, count=CHUNK_SLOTS)
        a.adds(v, v, cy, count=CHUNK_SLOTS)
    a.bar_v()

    du_b, dv_c, du_c, dv_b = work[0, :], work[1, :], work[2, :], work[3, :]
    area = slots[9, :]
    a.sub(du_b, slots[2, :], slots[0, :], count=CHUNK_SLOTS)
    a.sub(dv_c, slots[5, :], slots[1, :], count=CHUNK_SLOTS)
    a.sub(du_c, slots[4, :], slots[0, :], count=CHUNK_SLOTS)
    a.sub(dv_b, slots[3, :], slots[1, :], count=CHUNK_SLOTS)
    a.bar_v()
    a.mul(area, du_b, dv_c, count=CHUNK_SLOTS)
    a.mul(du_c, du_c, dv_b, count=CHUNK_SLOTS)
    a.bar_v()
    a.sub(area, area, du_c, count=CHUNK_SLOTS)
    a.bar_v()
    a.div(slots[10, :], ones[0, :], area, count=CHUNK_SLOTS)
    a.bar_all()


@a.func
def _emit_slot(projected, candidate, width, height, cull, exempt, use_exempt, ex_index,
               triangle, stage_f, stage_i, index):
    ua = a.load_scalar(projected, index=(0, candidate))
    va = a.load_scalar(projected, index=(1, candidate))
    ub = a.load_scalar(projected, index=(2, candidate))
    vb = a.load_scalar(projected, index=(3, candidate))
    ud = a.load_scalar(projected, index=(4, candidate))
    vd = a.load_scalar(projected, index=(5, candidate))
    area = a.load_scalar(projected, index=(9, candidate))
    xmin = _ceil_pixel(a.Min(ua, a.Min(ub, ud)), width)
    xmax = _floor_pixel(a.Max(ua, a.Max(ub, ud)), width)
    ymin = _ceil_pixel(a.Min(va, a.Min(vb, vd)), height)
    ymax = _floor_pixel(a.Max(va, a.Max(vb, vd)), height)
    live = area != 0.0 and xmin <= xmax and ymin <= ymax
    if live and area * cull > 0.0:
        live = use_exempt and a.load_scalar(exempt, index=ex_index) != 0
    if live:
        for field in a.unroll(11):
            value = a.load_scalar(projected, index=(field, candidate))
            a.store_scalar(stage_f, value, index=(field, index))
        ints = (triangle, 0, xmin, ymin, xmax - xmin + 1, ymax - ymin + 1)
        for field in a.unroll(6):
            a.store_scalar(stage_i, ints[field], index=(field, index))
    return a.cvt(1 if live else 0, a.i32)


@a.func
def _flush(sf, si, stage_f, stage_i, first, length):
    a.bar_all()
    sf[:, first:first + length] <<= stage_f[:, :length]
    si[:, first:first + length] <<= stage_i[:, :length]
    a.bar_all()


@a.func
def _clip_project_groups(
    chunks, visible_count, faces, vertices, exempt, camera, scratch_f, scratch_i, counts, chunk_capacity,
    group_count, face_base, triangle_count, triangle_base, attribute_base, use_exempt, worker, workers,
):
    polygon = a.alloc(a.f32, [4, 3], space=a.Position.UB)
    edges = a.alloc(a.f32, [8, 8], space=a.Position.UB)
    projected = a.alloc(a.f32, [11, CHUNK_SLOTS], space=a.Position.UB)
    face_ids = a.alloc(a.i32, [1, CHUNK_SLOTS], space=a.Position.UB)
    work = a.alloc(a.f32, [4, CHUNK_SLOTS], space=a.Position.UB)
    ones = a.alloc(a.f32, [1, CHUNK_SLOTS], space=a.Position.UB)
    stage_f = a.alloc(a.f32, [11, TRANSFER_SLOTS], space=a.Position.UB)
    stage_i = a.alloc(a.i32, [6, TRANSFER_SLOTS], space=a.Position.UB)
    total = a.alloc(a.i32, [1, 8], space=a.Position.UB)
    face_indices = a.alloc(a.i64, [1, 3 * FACE_CHUNK_SIZE], space=a.Position.UB)
    n_chunks = a.Min(a.load_scalar(visible_count, index=0), chunk_capacity)
    fx = a.load_scalar(camera, index=(0, 0))
    fy = a.load_scalar(camera, index=(0, 1))
    cx = a.load_scalar(camera, index=(0, 2))
    cy = a.load_scalar(camera, index=(0, 3))
    near = a.load_scalar(camera, index=(0, 4))
    cull = a.load_scalar(camera, index=(0, 5))
    width = a.cvt(a.load_scalar(camera, index=(0, 6)), a.i32)
    height = a.cvt(a.load_scalar(camera, index=(0, 7)), a.i32)

    a.dup(total, 0, count=8)
    a.dup(ones, 1.0, count=CHUNK_SLOTS)
    a.dup(projected, 1.0, count=11 * CHUNK_SLOTS)
    a.dup(edges[:6, :], 0.0, count=48)
    a.dup(edges[6, :], near, count=8)
    a.bar_all()
    for group in range(worker, group_count, workers):
        base = group * PROJECT_GROUP_CAPACITY
        end = a.Min((group + 1) * PROJECT_GROUP_CHUNKS, n_chunks)
        emitted = a.cvt(0, a.i32)
        used = a.cvt(0, a.i32)
        for item in range(group * PROJECT_GROUP_CHUNKS, end):
            face_start = a.load_scalar(chunks, index=item) * FACE_CHUNK_SIZE
            face_end = a.Min(face_start + FACE_CHUNK_SIZE, triangle_count)
            face_count = face_end - face_start
            if face_count > 0:
                first = 3 * (face_base + face_start)
                length = 3 * face_count
                face_indices[0, :length] <<= faces[first:first + length]
                a.bar_all()
            candidates = a.cvt(0, a.i32)
            for lane in range(face_count):
                face = face_start + lane
                index = 3 * lane
                points = (
                    _vertex(vertices, a.load_scalar(face_indices, index=(0, index))),
                    _vertex(vertices, a.load_scalar(face_indices, index=(0, index + 1))),
                    _vertex(vertices, a.load_scalar(face_indices, index=(0, index + 2))),
                )
                flags = (points[0][2] >= near, points[1][2] >= near, points[2][2] >= near)
                if flags[0] and flags[1] and flags[2]:
                    _stage_candidate(projected, face_ids, candidates, face,
                                     points[0], points[1], points[2])
                    candidates = candidates + 1
                elif flags[0] or flags[1] or flags[2]:
                    corners = _clip_polygon(points, flags, near, edges, polygon)
                    for fan in range(1, corners - 1):
                        _stage_candidate(projected, face_ids, candidates, face,
                                         _vertex(polygon, 0), _vertex(polygon, fan), _vertex(polygon, fan + 1))
                        candidates = candidates + 1
            if candidates > 0:
                _project_chunk(projected, work, ones, fx, fy, cx, cy)
                for candidate in range(candidates):
                    face = a.load_scalar(face_ids, index=(0, candidate))
                    live = _emit_slot(
                        projected, candidate, width, height, cull, exempt, use_exempt,
                        attribute_base + face, triangle_base + face, stage_f, stage_i, used,
                    )
                    used = used + live
                    if used == TRANSFER_SLOTS:
                        _flush(scratch_f, scratch_i, stage_f, stage_i, base + emitted, TRANSFER_SLOTS)
                        emitted = emitted + TRANSFER_SLOTS
                        used = a.cvt(0, a.i32)
        if used > 0:
            length = ((used + 7) >> 3) << 3
            for lane in range(used, length):
                for field in a.unroll(11):
                    a.store_scalar(stage_f, 0.0, index=(field, lane))
                for field in a.unroll(6):
                    a.store_scalar(stage_i, 0, index=(field, lane))
            _flush(scratch_f, scratch_i, stage_f, stage_i, base + emitted, length)
        a.store_scalar(total, emitted + used, index=(0, 0))
        a.bar_all()
        counts[group:group + 1, :] <<= total
        a.bar_all()


@a.kernel(mode="vec")
def robocasa_batch_clip_project_groups(
    chunks: a.GM[a.i32, ("views", 'chunk_capacity',)],
    chunk_extent: a.GM[a.i32, ("views", 1, 8)],
    faces: a.GM[a.i64, ('face_capacity', 3)],
    vertices: a.GM[a.f32, ("views", 'vertex_pitch',)],
    exempt: a.GM[a.i8, ('attribute_capacity',)],
    camera: a.GM[a.f32, ("views", 1, 8)],
    scratch_f: a.GM[a.f32, ("views", 11, 'scratch_capacity')],
    scratch_i: a.GM[a.i32, ("views", 6, 'scratch_capacity')],
    counts: a.GM[a.i32, ("views", 'group_count', 8)],
    chunk_capacity: a.i32,
    face_capacity: a.i32,
    vertex_count: a.i32,
    attribute_capacity: a.i32,
    scratch_capacity: a.i32,
    group_count: a.i32,
    face_base: a.i32,
    triangle_count: a.i32,
    triangle_base: a.i32,
    attribute_base: a.i32,
    vertex_pitch: a.i32,
    views: a.i32,
    exempt_views: a.i32,
):
    view, worker, workers = view_worker(views)
    vertices_view = vertices[view, :].reframe((vertex_count, 3), strides_elements=(3, 1))
    face_words = faces.reframe((3 * face_capacity,), strides_elements=(1,))
    _clip_project_groups(
        chunks[view, :], chunk_extent[view, 0, :1], face_words, vertices_view, exempt, camera[view, :, :],
        scratch_f[view, :, :], scratch_i[view, :, :], counts[view, :, :], chunk_capacity, group_count,
        face_base, triangle_count, triangle_base, attribute_base,
        ((exempt_views >> view) & 1) != 0, worker, workers,
    )
    return scratch_f, scratch_i, counts


@a.func
def _compact_projected_slots(scratch_f, scratch_i, ranges, sf, si, group_count, worker, workers):
    staged_f = a.alloc(a.f32, [11, TRANSFER_SLOTS], space=a.Position.UB)
    staged_i = a.alloc(a.i32, [6, TRANSFER_SLOTS], space=a.Position.UB)
    with a.auto_sync():
        for group in range(worker, group_count, workers):
            start = a.load_scalar(ranges, index=(group, 0))
            end = a.load_scalar(ranges, index=(group, 1))
            for base in range(start, end, TRANSFER_SLOTS):
                length = a.Min(TRANSFER_SLOTS, end - base)
                source = group * PROJECT_GROUP_CAPACITY + (base - start)
                staged_f[:, :length] <<= scratch_f[:, source:source + length]
                staged_i[:, :length] <<= scratch_i[:, source:source + length]
                sf[:, base:base + length] <<= staged_f[:, :length]
                si[:, base:base + length] <<= staged_i[:, :length]


@a.kernel(mode="vec")
def robocasa_batch_compact_projected_slots(
    scratch_f: a.GM[a.f32, ("views", 11, 'scratch_capacity')],
    scratch_i: a.GM[a.i32, ("views", 6, 'scratch_capacity')],
    ranges: a.GM[a.i32, ("views", 'group_count', 8)],
    sf: a.GM[a.f32, ("views", 11, 'slot_capacity')],
    si: a.GM[a.i32, ("views", 6, 'slot_capacity')],
    scratch_capacity: a.i32,
    group_count: a.i32,
    slot_capacity: a.i32,
    views: a.i32,
):
    view, worker, workers = view_worker(views)
    _compact_projected_slots(
        scratch_f[view, :, :], scratch_i[view, :, :], ranges[view, :, :], sf[view, :, :], si[view, :, :],
        group_count, worker, workers,
    )
    return sf, si
