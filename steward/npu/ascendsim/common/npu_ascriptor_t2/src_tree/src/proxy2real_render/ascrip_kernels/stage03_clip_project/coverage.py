"""Stage 03 AscendC lowering for the optional MuJoCo viewport projection.

Ascriptor 8222cd1 allocates bytes [0,14944) in UB. The additional vector
planes start at 16384 and end at 25088. Pin the full input, including the
compiler's UB layout, so an incompatible re-export fails before packaging.
"""

import hashlib
from pathlib import Path
from textwrap import indent

HEADER = "robocasa_batch_clip_project_groups_vec.h"
BASE_SHA256 = "31a8cb1a6efc9cef1f89ec890f870481f13dc685e6356a7ae6a15386cc9e3c01"


def _plane():
    """Generate 128-wide FP32 operations with the same barriers as the projection DSL."""
    lines = []

    def op(name, out, x, y, count=128):
        def ptr(plane):
            if plane == "one":
                return "ones.ptr()"
            buf, row = ("projected", plane) if plane < 9 else ("slope", plane - 9)
            return f"{buf}[{row * 128}].ptr()"

        repeat = count // 64
        if name in ("adds", "mins", "maxs"):
            args = f"(float)({y}), (uint8_t)({repeat}), 1, 1, 8, 8"
            if name != "adds":
                args += ", false, false"
        else:
            args = f"{ptr(y)}, (uint8_t)({repeat}), 1, 1, 1, 8, 8, 8"
        lines.extend([f"SetMaskCount(); SetVectorMask({count});",
                      f"v{name}({ptr(out)}, {ptr(x)}, {args});",
                      "SetMaskNorm(); ResetMask(); PipeBarrier<PIPE_V>();"])

    def det(out, a, b, c, d):
        op("mul", out, a, b)
        op("mul", 19, c, d)
        op("sub", out, out, 19)

    # Rows 9..12 are B-A and C-A. Rows 13..15 hold inverse depths.
    op("sub", 9, 2, 0, 256)
    op("sub", 11, 4, 0, 256)
    for i in range(3):
        op("div", 13 + i, "one", 6 + i)
    op("sub", 14, 14, 13)
    op("sub", 15, 15, 13)
    # Solve for d(1/z)/dx and d(1/z)/dy. Dampen nearly singular triangles.
    det(16, 9, 12, 11, 10)
    op("mul", 17, 16, 16)
    op("maxs", 17, 17, "1e-12f")
    op("div", 16, 16, 17)
    det(17, 14, 12, 15, 10)
    det(18, 9, 15, 11, 14)
    op("mul", 17, 17, 16)
    op("mul", 18, 18, 16)
    # At 2**15, one FP32 ulp is 1/256. Keep offsets for viewport clipping.
    op("adds", 20, 0, 49152., 768)
    op("adds", 20, 20, -49152., 768)
    op("sub", 9, 20, 0, 768)
    for i in range(3):
        op("mul", 15, 9 + 2 * i, 17)
        op("mul", 16, 10 + 2 * i, 18)
        op("add", 15, 15, 16)
        op("mul", 15, 15, 6 + i)
        op("maxs", 15, 15, -.05)
        op("mins", 15, 15, .05)
        op("adds", 15, 15, 1.)
        op("div", 6 + i, 6 + i, 15)
    op("adds", 0, 20, 0., 768)
    return "\n".join(lines)


def lower_projection(source):
    """Specialize the pinned Stage 03 kernel while sharing its original emit and DMA code."""
    if hashlib.sha256(source.encode()).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected Ascriptor stage 03 layout. Review UB offsets and emission before export.")
    source = source.replace("        const int32_t end = Min((group + 1) * 16, n_chunks);",
                            """        const bool gl8 = (exempt_views & 256) != 0;
        const int32_t chunks_per_group = gl8 && (exempt_views & 512) ? 3 : 16;
        int32_t coverage_status = gl8 ? 1 : 0;
        const int32_t end = Min((group + 1) * chunks_per_group, n_chunks);""")
    source = source.replace("mul_11 = group * 16;", "mul_11 = group * chunks_per_group;")
    source = source.replace("        total.store(0,", """        total.store(1, coverage_status);
        total.store(0,""")
    anchor = "                PipeBarrier<PIPE_V>();  // #485"
    vector = "const Tensor<float, Position::UB> slope((uint64_t)(16384));\nif (gl8) {\n"
    vector += indent(_plane(), "    ") + "\n}"
    source = source.replace(anchor, anchor + "\n" + indent(vector, " " * 16))

    start = source.index("                    if (live_2) {  // #700")
    info = source.index("                        stage_i.store(used_carry_1", start)
    choice = source.index("                    int32_t choice_6_state", info)
    flush = source.index("                    const int32_t used_1 =", choice)
    end = source.index("                const int32_t emitted_3 =", flush)
    template = Path(__file__).with_name("viewport.inc").read_text().rstrip()
    emit = source[start:info].replace("if (live_2)", "if (!clip_needed)").rstrip()
    block = indent(template, " " * 20).replace("                        // WRITE_PROJECTED", indent(emit, "    "))
    block += "\n" + source[info:choice].rsplit("}", 1)[0].rstrip() + "\n"
    block += indent(source[flush:end].replace("used_carry_1 + live_3", "used_carry_1 + 1"), "    ")
    return source[:start] + block + "                }\n" + source[end:]
