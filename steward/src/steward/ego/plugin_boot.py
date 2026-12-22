"""Executed only inside the isolated perception image. Nothing here runs in the robot process."""
import contextlib
import json
import struct
import sys
import traceback

import numpy as np


def dispatch(hooks, ctx):
    """Run all callbacks for one exposure in a single pipe round trip."""
    out = {"skip": [], "defer": [], "costs": [], "geometry": [], "apart": [], "notes": []}
    ds, tracks = ctx["detections"], ctx["tracks"]
    for d in ds:
        d["points"] = np.asarray(d["points"], dtype=float).reshape(-1, 3)
    for event in ctx["events"]:
        callback = hooks.get("on_" + event["kind"])
        if callback:
            note = callback(ctx, event)
            if note is not None:
                out["notes"].append(note)
    if "on_frame" in hooks:
        note = hooks["on_frame"](ctx)
        if note is not None:
            out["notes"].append(note)
    if "on_detection" in hooks:
        for i, d in enumerate(ds):
            accept = hooks["on_detection"](ctx, d)
            if isinstance(accept, np.bool_):
                accept = bool(accept)
            if accept is False:
                out["skip"].append(i)
            elif accept is not True and accept is not None:
                raise TypeError("on_detection returns True, False or None")
    ranked = []
    for cost, i, tid in ctx["pairs"]:
        if i in out["skip"]:
            continue
        if "on_association" in hooks:
            delta = hooks["on_association"](ctx, ds[i], tracks[tid], cost)
            if delta is not None:
                out["costs"].append([i, tid, delta])
                cost += delta
        ranked.append((cost, i, tid))
    used, matched = {}, set()
    for _, i, tid in sorted(ranked):
        if i not in used and tid not in matched:
            used[i] = tid
            matched.add(tid)
    for i, d in enumerate(ds):
        if i in out["skip"] or d["deferred"]:
            continue
        if i not in used and "on_track_create" in hooks:
            create = hooks["on_track_create"](ctx, d)
            if isinstance(create, np.bool_):
                create = bool(create)
            if create is False:
                out["defer"].append(i)
                continue
            if create is not True and create is not None:
                raise TypeError("on_track_create returns True, False or None")
        if "on_measurement" in hooks:
            fields = hooks["on_measurement"](ctx, d, tracks.get(used.get(i)))
            if fields is not None:
                out["geometry"].append([i, fields])
    if "on_merge" in hooks:
        apart = hooks["on_merge"](ctx)
        if apart is not None:
            out["apart"] = apart
    return out


def main():
    src, dest = sys.stdin.buffer, sys.stdout.buffer
    state = {}
    active = {}
    with contextlib.redirect_stdout(sys.stderr):
        while header := src.read(4):
            try:
                msg = json.loads(src.read(struct.unpack("!I", header)[0]))
                if "source" in msg:
                    scope = {"__name__": "steward_plugin", "np": np}
                    exec(compile(msg["source"], "plugin.py", "exec"), scope)
                    names = ("on_frame", "on_detection", "on_association", "on_track_create",
                             "on_measurement", "on_merge", "on_grasp", "on_review",
                             "on_estimate", "on_plan", "on_motion")
                    active = {k: scope[k] for k in names if callable(scope.get(k))}
                    if not active:
                        raise ValueError("define at least one supported on_* function")
                    result = {"hooks": list(active)}
                else:
                    h, w = msg.pop("image_shape")
                    msg["rgb"] = np.frombuffer(src.read(h*w*3), np.uint8).reshape(h, w, 3)
                    msg["depth_mm"] = np.frombuffer(src.read(h*w*2), "<u2").reshape(h, w)
                    msg["state"] = state
                    phase = msg.pop("phase", None)
                    result = active[phase](msg) if phase else dispatch(active, msg)
                reply = json.dumps({"seq": msg["seq"], "result": result}, allow_nan=False,
                                   default=lambda value: value.tolist()).encode()
            except Exception:
                reply = json.dumps({"error": traceback.format_exc()[-1600:]}).encode()
            dest.write(struct.pack("!I", len(reply)) + reply)
            dest.flush()


if __name__ == "__main__":
    main()
