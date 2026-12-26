"""Episode-scoped measurements for the optional Universal + Python engine.

One ID namespace, native planning. The protected copy is never given to native
SAM/VLM fusion. A motion ends the protection and requires a new observation.
"""
from __future__ import annotations

from copy import copy, deepcopy
import math

import numpy as np

from steward.ego import universal_runtime as native


def _text(x, name):
    if not isinstance(x, str) or not 1 <= len(x.strip()) <= 64 or not x.strip().isprintable():
        raise ValueError(f"{name} must be a non-empty string of at most 64 characters")
    return x.strip()


def _scalar(x, name, lo, hi):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not lo <= x <= hi:
        raise ValueError(f"{name} must be finite and between {lo} and {hi}")
    return float(x)


def _vector(x, name, lo, hi):
    if not isinstance(x, list) or len(x) != 3:
        raise ValueError(f"{name} must be a list of three values in metres")
    return np.array([_scalar(v, name, lo, hi) for v in x])


def _defaults(category):
    if category in native._OPENABLE_CATS:
        return ["pullable", "support-surface", "container"] + (
            ["pressable"] if category in native._PRESSABLE_CATS else [])
    if category in native._PURE_PRESSABLE_CATS:
        return ["pressable"]
    if category in native._SUPPORT_CATS:
        return ["support-surface"]
    if category == "panel":
        return []
    return ["graspable", "support-surface"] + (["container"] if category in native._CONTAINER_CATS else [])


def _measurement(row, ref, stamp, camera, handle):
    allowed = {"id", "label", "key", "center_m", "size_m", "yaw_deg", "confidence",
               "sigma_m", "affordances"}
    if set(row) - allowed:
        raise ValueError(f"unknown measurement fields: {sorted(set(row) - allowed)}")
    label = _text(row.get("label"), "label")
    category = native._prompt_to_category(label, {})
    pos = _vector(row.get("center_m"), "center_m", -30., 30.)
    size = _vector(row.get("size_m"), "size_m", .001, 15.)
    confidence = _scalar(row.get("confidence", .5), "confidence", 0., 1.)
    sigma = _scalar(row.get("sigma_m", .02), "sigma_m", .0001, 5.)
    yaw = math.radians(_scalar(row.get("yaw_deg", 0), "yaw_deg", -360., 360.))
    aff = row.get("affordances", _defaults(category))
    if not isinstance(aff, list) or len(aff) > 16:
        raise ValueError("affordances must be a list of up to 16 strings")
    # Replace the geometry as a unit. Old segmentation points, handle locations,
    # cavity bounds and VLM labels would otherwise override a corrected center.
    return native._TrackedObject(
        id=ref, category=category, categories={category: confidence}, label=label, manual_label=True,
        prompts=[], prompt_scores={}, center=pos, size=size, yaw=yaw,
        top_z=float(pos[2]+size[2]/2), bottom_z=float(pos[2]-size[2]/2),
        interior_z=None, rim_z=None, color="unknown", camera=camera,
        affordances=[_text(x, "affordance") for x in aff], confidence=confidence,
        uncertainty_m=sigma, last_seen=stamp, notes=f"Python measurement from {handle}")


class Measurements:
    def __init__(self, runtime):
        self.rt = runtime
        self.revision = 0
        self.records = {}     # stable key -> last measurement and freshness
        self.pinned = {}      # native ID -> immutable reference geometry
        self._fuse = runtime._fuse_frame_instances
        self._refresh = runtime._refresh_perception
        self._forget = runtime.forget
        runtime._fuse_frame_instances = self._fuse_and_restore
        runtime._refresh_perception = self._refresh_and_restore
        runtime.forget = self._forget_measurement

    def _held(self):
        return {self.rt.held_id, self.rt.holding_left, self.rt.holding_right} - {None}

    def snapshot(self):
        with self.rt._lock:
            return deepcopy(list(self.records.values()))

    def _changed(self):
        rt = self.rt
        self.revision += 1
        rt.version += 1
        # A changed support can affect even a receipt targeting a different ID.
        for r in rt.receipts.values():
            if not r["used"] and r["feasible"]:
                r.update(feasible=False, withinRiskLimit=False,
                         issues=[*r["issues"], "Python scene changed. Predict again."])
        rt._update_relations()

    def commit(self, rows, handle, stamp, sample):
        """Publish a validated batch atomically. Use the returned id in native skills."""
        rt = self.rt
        if not isinstance(rows, list) or not 1 <= len(rows) <= 48:
            raise ValueError("ego_updates must contain 1..48 measurements")
        stamp = float(stamp)
        if not math.isfinite(stamp) or abs(stamp - float(sample["stamp"])) > 1e-5:
            raise ValueError("measurement timestamp must match the RGB-D frame")
        camera = str(sample["camera"])
        with rt._lock:
            if getattr(rt.current_job, "state", None) == "running":
                raise ValueError("wait for the running skill before correcting objects")
            if stamp + 1e-5 < rt.stamp:
                raise ValueError("motion advanced past this frame. Measure again.")
            ids = copy(rt._next_eid)
            rules = getattr(rt, "core_rules", None)
            by_id = {x["id"]: key for key, x in self.records.items()}
            batch, records = {}, {}
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("each measurement must be a dictionary")
                key = _text(row.get("key"), "key")
                prev = self.records.get(key)
                ref = row.get("id")
                if ref is not None:
                    ref = _text(ref, "id")
                    if ref not in rt.objects and ref not in by_id:
                        raise ValueError("unknown native id. Omit id to create a new track.")
                    if prev and prev["id"] != ref and (prev["id"] in rt.objects or not prev["requires_measurement"]):
                        raise ValueError("key already bound to a different active id")
                elif prev:
                    ref = prev["id"]
                else:
                    ref = f"e:{next(ids)}"
                if ref in by_id and by_id[ref] != key:
                    raise ValueError("native id already bound to a different key")
                if ref in batch or key in records:
                    raise ValueError("duplicate measurement in one transaction")
                if ref in self._held():
                    raise ValueError("the gripper owns the held pose until release")
                if prev and (stamp + 1e-5 < prev["stamp"] or
                             (prev["requires_measurement"] and prev["frame"] == handle)):
                    raise ValueError("supply a fresh frame for this measurement")
                obj = _measurement(row, ref, stamp, camera, handle)
                if rules is not None:
                    raw = obj.confidence
                    adjusted = rules.estimate(raw, obj.uncertainty_m, float(obj.size.min()))
                    obj.confidence = _scalar(adjusted, "core confidence", 0., raw)
                    obj.categories[obj.category] = obj.confidence
                    rt.audit("core", function="estimate", before=raw, after=obj.confidence)
                batch[ref] = obj
                records[key] = dict(key=key, id=ref, label=obj.label, center_m=obj.center.tolist(),
                                    size_m=obj.size.tolist(), yaw_deg=math.degrees(obj.yaw),
                                    confidence=obj.confidence, sigma_m=obj.uncertainty_m,
                                    affordances=list(obj.affordances), frame=handle, stamp=stamp,
                                    camera=camera, state="measured", requires_measurement=False,
                                    revision=self.revision + 1)
            rt._next_eid = ids
            self.pinned.update(batch)
            self.records.update(records)
            rt.objects.update(deepcopy(batch))
            self._changed()
            return deepcopy(list(records.values()))

    def _restore(self):
        """Never pin an object to its old location after physical motion."""
        rt = self.rt
        moving = getattr(rt.current_job, "state", None) == "running"
        held = self._held()
        restored = {}
        for ref, obj in self.pinned.items():
            if ref in held or (moving and rt.stamp > obj.last_seen + 1e-5):
                continue
            restored[ref] = deepcopy(obj)
        if restored:
            rt.objects.update(restored)
            rt._update_relations()
        return restored

    def _fuse_and_restore(self, *args, **kwargs):
        with self.rt._lock:
            try:
                promoted = self._fuse(*args, **kwargs)
            finally:
                corrected = self._restore()
            return [corrected.get(o.id, o) for o in promoted]

    def _refresh_and_restore(self, *args, **kwargs):
        # SAM/network I/O must stay outside the runtime lock.
        try:
            result = self._refresh(*args, **kwargs)
        finally:
            with self.rt._lock:
                corrected = self._restore()
        # Native VLM and RGB-D fallbacks may modify or remove an object after
        # the initial fusion. Keep the returned geometry aligned with predict.
        with self.rt._lock:
            for item in result.get("objects", []):
                if item["id"] in corrected:
                    item.update(self.rt._obj_to_summary(corrected[item["id"]], self.rt.stamp))
            for item in result.get("visible", []):
                obj = corrected.get(item["id"])
                if obj is not None:
                    item.update(category=obj.category, position=obj.center.tolist(),
                                sizeM=obj.size.tolist(), confidence=obj.confidence, notes=obj.notes)
        return result

    def invalidate(self):
        rt = self.rt
        with rt._lock:
            held = self._held()
            changed = False
            for entry in self.records.values():
                ref = entry["id"]
                if ref not in self.pinned and entry["state"] != "held":
                    continue
                if ref not in held:
                    rt.objects.pop(ref, None)
                entry.update(state="held" if ref in held else "stale",
                             requires_measurement=True, revision=self.revision + 1)
                changed = True
            self.pinned.clear()
            if changed:
                self._changed()

    def _forget_measurement(self, request):
        with self.rt._lock:
            if request.get("entity") in self._held():
                raise ValueError("cannot forget a held object")
            result = self._forget(request)
            ref = result["id"]
            if self.pinned.pop(ref, None) is not None:
                self.records = {k: r for k, r in self.records.items() if r["id"] != ref}
                self._changed()
            return result


def attach(runtime):
    """Attach to just this instance. Other Universal instances remain unchanged."""
    with runtime._lock:
        if not hasattr(runtime, "_python_measurements"):
            runtime._python_measurements = Measurements(runtime)
        return runtime._python_measurements
