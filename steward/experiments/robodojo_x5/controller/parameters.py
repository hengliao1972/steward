"""Translation of validated stage constraints. Unit is millimetres or degrees."""

from math import isfinite

from .device import check


def bounded(x, lo, hi):
    return type(x) in (float, int) and lo <= x <= hi and isfinite(x)


def validate(op, p):
    if op == "align":
        check(
            p.get("relation") in ("coaxial", "center_on_axis")
            and bounded(p.get("standoffMM"), 25, 35)
            and bounded(p.get("maxTurnDeg"), 0, 8)
            and (p["relation"] == "coaxial" or p["maxTurnDeg"] == 0),
            "invalid alignment limits",
        )
        names = ["relation", "standoffMM", "maxTurnDeg"]
    elif op == "move":
        inward = p.get("direction") == "inward"
        check(
            (inward or p.get("direction") == "outward")
            and p.get("preserveGrasp") is True
            and bounded(p.get("depthMM"), 18 if inward else 12, 25 if inward else 24),
            "invalid direction, stroke or grasp constraint",
        )
        move_limits(p)
        names = ["direction", "depthMM", "preserveGrasp"] + (
            ["constraints"] if "constraints" in p else []
        )
    else:
        return {}
    return {k: p[k] for k in names}


DEFAULTS = dict(
    maintain="coaxial",
    maxLateralErrorMM=3,
    allowRotation=False,
    allowBackoff=False,
    maxRetries=0,
)
PROPOSED = dict(DEFAULTS, allowRotation=True, allowBackoff=True, maxRetries=2)


def move_limits(p):
    extra = p.get("constraints", {})
    check(
        type(extra) is dict and set(extra) <= set(DEFAULTS),
        "unsupported move constraints",
    )
    c = dict(DEFAULTS, **extra)
    check(
        c["maintain"] == "coaxial"
        and bounded(c["maxLateralErrorMM"], 0.5, 5)
        and type(c["allowRotation"]) is bool
        and type(c["allowBackoff"]) is bool
        and type(c["maxRetries"]) is int
        and 0 <= c["maxRetries"] <= 2,
        "invalid limits, permission or retry count",
    )
    check(
        not c["maxRetries"] or c["allowBackoff"],
        "retry requires explicit backoff permission",
    )
    check(
        p.get("direction") != "outward" or "constraints" not in p,
        "omit constraints for an outward stroke",
    )
    return c
