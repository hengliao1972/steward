"""Local verification of the XR-Harness contracts adapted to steward:
Watcher verdict contract, causal context fence + takeover, control lease/tool profile/stop latch.
"""

from __future__ import annotations

import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego import receipt_lifecycle as R
from steward.ego.context_fence import ContextFence, ContextConflict
from steward.ego.control_lease import ControlLease, ToolProfile
from steward.ego.estimator import Track
from steward.ego.runtime import EgoRuntime, RobotLink
from steward.ego.skills import Job, SkillExecutor
from steward.ego.watcher import (COMPLETE, ONGOING, RECOVERABLE, UNRECOVERABLE, Watcher, binding)


# ------------------------------------------------------------------ #2 Watcher


def test_watcher_maps_outcome_to_four_states():
    w = Watcher("rules")
    b = binding("rcpt-1", "job-1", 0, 3)
    assert w.verdict_from_outcome(b, {"status": "verified", "source": "postcondition_observed"})["state"] == COMPLETE
    assert w.verdict_from_outcome(b, {"status": "failed", "reason": "timed out"})["state"] == RECOVERABLE
    assert w.verdict_from_outcome(b, {"status": "failed", "reason": "gripper lost the cloth"})["state"] == UNRECOVERABLE
    assert w.verdict_from_outcome(b, {"status": "unknown", "reason": "no verifier"})["state"] == ONGOING


def test_watcher_drops_stale_verdicts_and_none_mode_never_completes():
    w = Watcher("rules")
    old = binding("rcpt-1", "job-1", 0, 1)
    current = binding("rcpt-1", "job-1", 0, 2)
    v = w.verdict_from_outcome(old, {"status": "verified"})
    rejected = w.submit(v, current)
    assert rejected["accepted"] is False and rejected["stale"] is True
    assert w.step_verdict(0, current) is None
    accepted = w.submit(w.verdict_from_outcome(current, {"status": "verified"}), current)
    assert accepted["accepted"] is True and w.is_complete("job-1") is True
    # The same verdict becomes stale as soon as the belief moves on.
    assert w.step_verdict(0, binding("rcpt-1", "job-1", 0, 3)) is None
    assert w.step_verdict(0, current)["state"] == COMPLETE
    # none mode: passive watcher never fabricates complete.
    passive = Watcher("none")
    verdict = passive.verdict_from_outcome(current, {"status": "verified"})
    assert verdict["state"] == ONGOING
    passive.submit(verdict, current)
    assert passive.is_complete("job-1") is False


def _runtime_with_pick():
    rt = EgoRuntime(RobotLink("http://127.0.0.1:1"), steward_bot().to_dict())
    t = Track(id="e:91", category_counts={"box": 1}, pos=np.array([.5, .3, .78], float),
              var=np.full(3, .01 ** 2), yaw=0, yaw_var=.01, size=np.array([.08, .06, .04], float),
              observations=8, first_seen=0, last_seen=rt.estimator.stamp)
    rt.estimator.tracks["e:91"] = t
    return rt


def test_runtime_skill_finish_attaches_bound_watcher_verdict():
    rt = _runtime_with_pick()
    job = Job("job-1", "pick", "rcpt-1", state="succeeded", started=1.0, finished=2.0,
              postcondition={"bindingStatus": "verified", "holdingDetected": True, "requestedTarget": "e:91"})
    job.lifecycle = R.admitted("rcpt-1", "pick", stamp=1.0)
    R.finish(job, stamp=2.0)
    rt._skill_finished(job)
    verdict = job.to_dict()["watcherVerdict"]
    assert verdict["state"] == COMPLETE and verdict["mode"] == "rules"
    assert verdict["binding"] == binding("rcpt-1", "job-1", 0, rt.estimator.version)


# ------------------------------------------------------- #3 causal fence / takeover


def test_fence_rejects_stale_write_and_returns_latest_context():
    fence = ContextFence("run-1")
    v0 = fence.snapshot()
    ok, latest, mism = fence.check(v0)
    assert ok and not mism
    fence.bump("plan_rev")  # plan revised after the prediction
    ok, latest, mism = fence.check(v0)
    assert not ok and mism == ["plan_rev"] and latest["plan_rev"] == 1
    with pytest.raises(ContextConflict) as excinfo:
        fence.require(v0, what="skill_run pick")
    assert excinfo.value.latest == latest and "plan_rev" in str(excinfo.value)
    # epoch is monotonic and part of the context
    e0 = fence.snapshot()["permission_epoch"]
    fence.bump("permission_epoch")
    fence.bump("permission_epoch")
    assert fence.snapshot()["permission_epoch"] == e0 + 2


def test_runtime_predict_run_fence_and_instruction_injection(monkeypatch):
    rt = _runtime_with_pick()
    receipt = rt.predict("pick", {"target": "e:91"})
    assert receipt["feasible"] and receipt["contextVersion"] == rt.context_version()
    states = []

    def start(skill, r):
        states.append((skill, r["params"].get("target")))
        return type("J", (), {"to_dict": lambda self: {"state": "succeeded"}})()

    monkeypatch.setattr(rt.executor, "start", start)

    # A plan revision after prediction stales the receipt: run is rejected atomically with latest.
    rt.set_plan({"goal": "sort", "steps": [{"name": "pick", "status": "active"}]})
    with pytest.raises(ContextConflict) as excinfo:
        rt.run(receipt["id"])
    assert excinfo.value.latest["plan_rev"] == rt.context_version()["plan_rev"]
    assert states == []

    # A fresh prediction in the new context runs, and an instruction carrying the old context is refused.
    fresh = rt.predict("pick", {"target": "e:91"})
    stale_instruction = rt.apply_instruction({"context": receipt["contextVersion"], "instruction": "put it on the plate"})
    assert stale_instruction["accepted"] is False and stale_instruction["latest"] == rt.context_version()
    good_instruction = rt.apply_instruction({"context": fresh["contextVersion"], "instruction": "put it on the plate"})
    assert good_instruction["accepted"] is True
    rt.run(fresh["id"])
    assert len(states) == 1

    # Human takeover = monotonic permission epoch; old receipts rejected; resume in the same session.
    rt.executor.stop = lambda: {}  # dead robot link: stop is a no-op in this unit test
    rt.acquire_control("human")
    assert rt.control() == {"owner": "human"}
    with pytest.raises(ContextConflict):  # same receipt, but the epoch moved: stale by fence
        rt.run(fresh["id"], owner="human")
    rt.end_takeover("human")
    assert rt.control() == {"owner": None}
    resumed = rt.predict("pick", {"target": "e:91"})
    rt.run(resumed["id"])
    assert len(states) == 2


# -------------------------------------- #6 control lease / tool profile / stop latch


def test_control_lease_expires_and_reclaims_a_leaked_turn():
    clock = {"t": 100.0}
    lease = ControlLease(ttl_s=10.0)
    lease.now = lambda: clock["t"]
    a = lease.acquire("operator")
    with pytest.raises(PermissionError):
        lease.acquire("robot")
    assert lease.may_control("operator") and not lease.may_control("robot")
    clock["t"] += 11.0  # the failed turn never released its lock
    assert lease.status()["expired"] is True and lease.status()["owner"] is None
    b = lease.acquire("robot")
    assert b["epoch"] > a["epoch"]
    assert lease.may_control("robot")


def test_runtime_control_lease_epoch_and_status():
    rt = _runtime_with_pick()
    rt.executor.stop = lambda: {}  # dead robot link: stop is a no-op
    before = rt.context_version()["permission_epoch"]
    rt.acquire_control("operator")
    assert rt.control() == {"owner": "operator"}
    status = rt.control_status()
    assert status["busy"] is True and status["owner"] == "operator" and status["expiresInS"] > 0
    assert status["fence"]["permission_epoch"] == before + 1
    rt.release_control("operator")
    assert rt.control() == {"owner": None}
    assert rt.context_version()["permission_epoch"] == before + 2


def test_frozen_tool_profile_rejects_tools_outside_the_profile():
    rt = _runtime_with_pick()
    rt.freeze_tool_profile("operator", ["skill_run", "skill_status"])
    assert rt.tool_profile("operator")["tools"] == ["skill_run", "skill_status"]
    rt.check_tool("operator", "skill_run")
    with pytest.raises(PermissionError):
        rt.check_tool("operator", "ego_forget")
    # Another owner is unaffected by this profile.
    rt.check_tool("robot", "ego_forget")
    unit = ToolProfile()
    unit.freeze("a", ["x"])
    assert unit.check("a", "y")[0] is False and unit.check("a", "x")[0] is True


def test_control_lease_is_renewed_by_an_active_turn():
    rt = _runtime_with_pick()
    rt.executor.stop = lambda: {}
    clock = {"t": 0.0}
    rt._lease.now = lambda: clock["t"]
    rt.acquire_control("operator")
    clock["t"] = 800.0  # past half the 900 s lease, still inside
    rt._check_control("operator")  # an active turn touches control: the lease renews
    clock["t"] = 1600.0  # 1600 s since acquire, but only 800 s since renewal
    assert rt.control()["owner"] == "operator"
    clock["t"] = 2000.0  # >900 s without activity: the leaked lease is reaped
    assert rt.control()["owner"] is None


def test_swollen_held_box_is_restored_from_the_pre_grasp_snapshot():
    from copy import deepcopy

    rt = _runtime_with_pick()
    track = Track(id="e:31", category_counts={"car_body": 1}, pos=np.array([1.2, 0.06, .94]),
                  var=np.full(3, .01 ** 2), yaw=0, yaw_var=.01, size=np.array([.11, .074, .162]),
                  observations=8, first_seen=0, last_seen=rt.estimator.stamp)
    rt.estimator.tracks["e:31"] = track
    rt.estimator._binding_pickup_snapshot = deepcopy(track)
    # The pick approach fused neighbours' points into the load's box.
    track.size = np.array([.111, 1.362, .368])
    rt._clamp_held_size(track)
    assert track.size.tolist() == [.11, .074, .162]
    # A modest change (within the guard) is left to the normal perception path.
    track.size = np.array([.13, .08, .17])
    rt._clamp_held_size(track)
    assert track.size.tolist() == [.13, .08, .17]


def test_unconfirmed_stop_latches_motion_and_safe_stop_bypasses_locks():
    rt = _runtime_with_pick()
    rt.executor.stop = lambda: {}  # dead robot link: stop is a no-op
    rt.acquire_control("operator")
    original_stop = rt.executor.stop

    def broken_stop():
        raise RuntimeError("controller did not answer")

    rt.executor.stop = broken_stop
    # safe_stop ignores ownership and any run lock: it always attempts the stop.
    result = rt.safe_stop(owner="someone-else")
    assert result["stopUnconfirmed"] is True and result["blockedMotion"] is True
    assert rt.stop_latch_state()["stopUnconfirmed"] is True
    with pytest.raises(PermissionError) as excinfo:
        rt.predict("pick", {"target": "e:91"})
    assert "unconfirmed" in str(excinfo.value)
    # A still-running job likewise keeps the latch until the stop is confirmed.
    rt.executor.stop = original_stop
    confirmed = rt.confirm_stopped()
    assert confirmed["confirmed"] is True and rt.stop_latch_state()["stopUnconfirmed"] is False
    assert rt.predict("pick", {"target": "e:91"})["feasible"]
