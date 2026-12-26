"""Local verification of observation provenance/time gating, capability registry and Monitor chronicle."""

from __future__ import annotations

import json

import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego import observation_meta as om
from steward.ego.capability_registry import CapabilityRegistry
from steward.ego.estimator import Track
from steward.ego.monitor_chronicle import MonitorChronicle
from steward.ego.runtime import EgoRuntime, RobotLink


def _runtime_with_pick():
    rt = EgoRuntime(RobotLink("http://127.0.0.1:1"), steward_bot().to_dict())
    return rt


def _track(rt, id_="e:91", pos=(.5, .3, .78), last_seen=None):
    t = Track(id=id_, category_counts={"box": 1}, pos=np.array(pos, float),
              var=np.full(3, .01 ** 2), yaw=0, yaw_var=.01, size=np.array([.08, .06, .04], float),
              observations=8, first_seen=0, last_seen=rt.estimator.stamp if last_seen is None else last_seen)
    rt.estimator.tracks[id_] = t
    return t


# ------------------------------------------- #4 observation provenance + time gating


def test_observation_gate_accepts_fresh_and_rejects_future_stale_skew_and_missing():
    now = 10.0
    meta = om.observation("camera", 9.99, clock_id="world-sim", frame_id="world", skew_s=0.02)
    assert om.gate(meta, now) == (True, "accepted")
    assert om.gate(om.observation("camera", now + 0.06, clock_id="w", frame_id="world"), now)[0] is False
    assert om.gate(om.observation("camera", now + 0.04, clock_id="w", frame_id="world"), now)[0] is True  # < 50 ms
    assert om.gate(om.observation("camera", now - 5.0, clock_id="w", frame_id="world"), now)[0] is False  # stale
    assert om.gate(om.observation("camera", now - 0.1, clock_id="w", frame_id="world", skew_s=0.15), now)[0] is False
    assert om.gate(om.observation("camera", now - 0.1, clock_id="w", frame_id="world", skew_s=0.09), now)[0] is True
    assert om.gate(None, now)[0] is False
    assert om.gate({"source": "x", "clockId": "w", "frameId": "world"}, now)[0] is False  # missing time


def test_fresh_read_reports_provenance_and_gates_stale_belief():
    rt = _runtime_with_pick()
    now = float(rt.estimator.stamp)
    _track(rt, "e:91", last_seen=now - 0.5)
    _track(rt, "e:92", pos=(.2, .1, .8), last_seen=now - 10.0)
    rt._fresh_look_once = lambda eid: False  # no robot link in a unit test
    fresh = rt.fresh_read("e:91", max_age_s=2.0)
    assert fresh["accepted"] is True and fresh["meta"]["clockId"] == "world-sim"
    assert fresh["meta"]["frameId"] == "world" and fresh["meta"]["sourceTs"] == pytest.approx(round(now - 0.5, 4))
    stale = rt.fresh_read("e:92", max_age_s=2.0)
    assert stale["accepted"] is False and "stale" in stale["reason"]
    missing = rt.fresh_read("e:404")
    assert missing["observed"] is False and missing["accepted"] is False


# ------------------------------------------- #5 capability contract + permission matrix


def test_capability_registry_digest_permission_matrix_and_batch():
    reg = CapabilityRegistry()
    pick = reg.declare("robot", "pick", schema={"target": "entity"}, frame="world", completion_rule="held")
    reg.declare("robot", "place", schema={"target": "entity"}, frame="world")
    cap = reg.declare("cam", "rgb", schema={"camera": "string"})
    assert len(pick["digest"]) == 16 and len(cap["digest"]) == 16
    assert {c["capability"] for c in reg.describe()} == {"pick", "place", "rgb"}
    # pinned digest matches live → accepted
    assert reg.write("robot", "pick", pick["digest"])["accepted"] is True
    # stale digest (redeclared contract) → fail fast
    reg.declare("robot", "pick", schema={"target": "entity", "grasp": "string"}, frame="world")
    stale = reg.write("robot", "pick", pick["digest"])
    assert stale["accepted"] is False and "digest mismatch" in stale["reason"]
    # permission matrix: disabled capability is hidden from Describe and refused on write
    reg.set_enabled("robot", "pick", False)
    assert "pick" not in {c["capability"] for c in reg.describe()}
    assert reg.write("robot", "pick")["accepted"] is False
    # batch is all-or-nothing
    batch = [{"instanceId": "robot", "capability": "place"},
             {"instanceId": "robot", "capability": "pick"}]
    rejected = reg.write_batch(batch)
    assert rejected["accepted"] is False and rejected["rejected"]["capability"] == "pick"
    reg.set_enabled("robot", "pick", True)
    assert reg.write_batch(batch)["accepted"] is True


def test_runtime_pins_contract_digest_and_revalidates_before_write():
    rt = _runtime_with_pick()
    _track(rt, "e:91")
    receipt = rt.predict("pick", {"target": "e:91"})
    assert receipt["contractDigest"] == rt.capabilities.digest_for("robot", "pick")
    starts = []

    def start(skill, r):
        starts.append(skill)
        return type("J", (), {"to_dict": lambda self: {"state": "succeeded"}})()

    old_start = rt.executor.start
    rt.executor.start = start
    # Disabling the capability makes run fail fast (no motion).
    rt.set_capability_enabled("pick", False)
    assert "pick" not in {c["capability"] for c in rt.describe_capabilities()["capabilities"]}
    with pytest.raises(PermissionError) as excinfo:
        rt.run(receipt["id"])
    assert "disabled" in str(excinfo.value) and starts == []
    rt.set_capability_enabled("pick", True)
    rt.executor.start = old_start


# ------------------------------------------- #7 Monitor chronicle + fresh Read


def test_monitor_chronicle_records_only_changes_and_compresses_many_frames():
    mon = MonitorChronicle(max_entries=50, window=10)
    raw = []
    objects = [{"id": "e:1", "category": "cup", "position": [0.2, 0.3]},
               {"id": "e:2", "category": "box", "position": [0.5, 0.1]}]
    for frame in range(100):
        raw.append(json.dumps(objects))
        mon.observe(1.0 + frame * 0.1, objects)
    assert len(mon.entries) == 2  # appeared once each, 98 quiet frames add nothing
    mon.observe(11.0, [{"id": "e:1", "category": "cup", "position": [0.26, 0.3]},
                       {"id": "e:2", "category": "box", "position": [0.5, 0.1]}])
    assert mon.entries[-1]["event"] == "moved" and mon.entries[-1]["entity"] == "e:1"
    mon.observe(12.0, [{"id": "e:1", "category": "mug", "position": [0.26, 0.3]},
                       {"id": "e:2", "category": "box", "position": [0.5, 0.1], "uncertain": True}])
    assert [e["event"] for e in mon.entries][-2:] == ["changed", "unclear"]
    mon.observe(13.0, [{"id": "e:1", "category": "mug", "position": [0.26, 0.3]}])
    assert mon.entries[-1]["event"] == "vanished" and mon.entries[-1]["entity"] == "e:2"
    summary = mon.summary()
    assert len(summary["text"]) < 0.05 * len("\n".join(raw))  # a tiny fraction of the raw frames
    assert summary["unclear"] and "unclear" in summary["text"]
    assert len(mon.entries) <= 50  # bounded memory


def test_runtime_chronicle_and_single_fresh_read_pairing():
    rt = _runtime_with_pick()
    now = float(rt.estimator.stamp)
    _track(rt, "e:91", last_seen=now - 0.1)
    rt._update_chronicle()
    first = rt.monitor_chronicle()["count"]
    assert first == 1 and "e:91" in rt.monitor_chronicle()["text"]
    rt._update_chronicle()  # unchanged scene adds nothing
    assert rt.monitor_chronicle()["count"] == first
    rt.estimator.tracks["e:91"].pos = np.array([.6, .3, .78])
    rt.estimator.tracks["e:91"].last_seen = float(rt.estimator.stamp)
    rt._update_chronicle()
    chronicle = rt.monitor_chronicle()
    assert chronicle["count"] == 2 and "moved" in chronicle["text"]
    read = rt.fresh_read("e:91")  # the one fresh Read the planner needs before deciding
    assert read["accepted"] is True and read["entity"] == "e:91"
