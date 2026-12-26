"""Receipt lifecycle: admitted -> controller_ack -> state_reached -> outcome_verified.

Execution success is kinematic only.  The outcome verdict comes from post-execution evidence,
never from ``job.state == "succeeded"``, and an unverified success is flagged explicitly.
"""

from __future__ import annotations

import pytest

from steward.ego import receipt_lifecycle as R
from steward.ego.skills import Job, SkillExecutor


def _state() -> dict:
    return {"stamp": 1.0, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            "joints": {"lift": 0.6, "reach": 0.1},
            "gripper": {"state": "open", "holding": False}, "entities": {}, "toolOffset": 0.26}


def _admitted(skill: str, state: str = "succeeded", postcondition=None, posterior=None) -> Job:
    job = Job("job-1", skill, "rcpt-1", state=state, started=1.0, finished=2.0,
              postcondition=postcondition, posterior=posterior)
    job.lifecycle = R.admitted("rcpt-1", skill, stamp=1.0)
    return job


def test_stages_run_in_order_and_observed_place_is_verified():
    job = _admitted("place", postcondition={"status": "observed", "entity": "e:1",
                                            "deltaXYM": [0.01, -0.02], "observation": {"centreM": [.2, .3, .78]}})
    R.controller_ack(job, stamp=1.1)
    R.finish(job, stamp=2.0)
    lc = job.to_dict()["lifecycle"]
    assert list(lc["stages"]) == ["admitted", "controller_ack", "state_reached", "outcome_verified"]
    assert lc["stage"] == "outcome_verified"
    assert lc["outcome"]["status"] == "verified" and lc["outcome"]["verified"] is True
    assert lc["outcome"]["source"] == "postcondition_observed"
    assert lc["claimedSuccess"] is True and lc["unverifiedSuccess"] is False


def test_kinematic_success_without_evidence_stays_unknown_and_is_flagged():
    """The core change: state=succeeded alone no longer reads as a verified outcome."""
    job = _admitted("navigate")
    R.controller_ack(job, stamp=1.1)
    R.finish(job, stamp=2.0)
    lc = job.to_dict()["lifecycle"]
    assert job.state == "succeeded"
    assert lc["outcome"]["status"] == "unknown" and lc["outcome"]["verified"] is None
    assert lc["claimedSuccess"] is True and lc["unverifiedSuccess"] is True


def test_place_without_post_release_observation_is_unknown():
    job = _admitted("place", postcondition={"ok": None, "status": "unknown", "reason": "no observation"})
    R.finish(job, stamp=2.0)
    outcome = job.to_dict()["lifecycle"]["outcome"]
    assert outcome["status"] == "unknown" and outcome["verified"] is None
    assert job.to_dict()["lifecycle"]["unverifiedSuccess"] is True


def test_place_posterior_look_counts_as_fresh_observation():
    job = _admitted("place", posterior={"observed": True, "p": [.6, 0.0, .78]})
    R.finish(job, stamp=2.0)
    outcome = job.to_dict()["lifecycle"]["outcome"]
    assert outcome["status"] == "verified" and outcome["source"] == "posterior_look"


def test_pick_binding_decides_the_verdict():
    for binding, status, verified in (("verified", "verified", True),
                                      ("contradicted", "failed", False),
                                      ("tentative", "unknown", None)):
        job = _admitted("pick", postcondition={"bindingStatus": binding, "holdingDetected": binding == "verified",
                                               "requestedTarget": "e:1"})
        R.finish(job, stamp=2.0)
        outcome = job.to_dict()["lifecycle"]["outcome"]
        assert (outcome["status"], outcome["verified"]) == (status, verified), binding


def test_assembly_completion_gate_decides_the_verdict():
    job = _admitted("seat_screw", postcondition={
        "completionGate": [False, None, "not seated"], "seatDelivery": [True, None, "delivered"]})
    R.finish(job, stamp=2.0)
    outcome = job.to_dict()["lifecycle"]["outcome"]
    assert outcome["status"] == "failed" and outcome["verified"] is False
    assert outcome["evidence"]["decisive"] == "completionGate"
    job = _admitted("seat_screw", postcondition={"completionGate": [True, None, "seated"]})
    R.finish(job, stamp=2.0)
    assert job.to_dict()["lifecycle"]["outcome"]["status"] == "verified"


def test_failed_skill_is_a_failed_outcome():
    job = _admitted("place", state="failed", postcondition={"status": "observed"})
    R.finish(job, stamp=2.0)
    outcome = job.to_dict()["lifecycle"]["outcome"]
    assert outcome["status"] == "failed" and outcome["verified"] is False
    assert job.to_dict()["lifecycle"]["unverifiedSuccess"] is False


def test_bare_job_keeps_its_wire_shape():
    job = Job("j", "navigate", "r", message="original")
    R.finish(job, stamp=2.0)  # no lifecycle attached: nothing invented, nothing crashes
    assert "lifecycle" not in job.to_dict()


def test_executor_records_lifecycle_end_to_end_for_a_failing_skill():
    executor = SkillExecutor(lambda cmd: None, _state, lambda _t: None)
    job = executor.start("dance", {"id": "nope"})
    executor.wait(job.id, 5)
    assert job.state == "failed"
    lc = job.to_dict()["lifecycle"]
    assert list(lc["stages"]) == ["admitted", "controller_ack", "state_reached", "outcome_verified"]
    assert lc["outcome"]["status"] == "failed" and lc["unverifiedSuccess"] is False


def test_executor_records_acknowledged_kinematic_success_as_unverified():
    executor = SkillExecutor(lambda cmd: None, _state, lambda _t: None)
    executor._drive = lambda *a, **kw: None  # navigate finishes kinematically; no verifier exists for it
    job = executor.start("navigate", {"id": "nav", "plan": {"path": [[0.0, 0.0, 0.0]], "yaw": 0.0}})
    executor.wait(job.id, 5)
    assert job.state == "succeeded"
    lc = job.to_dict()["lifecycle"]
    assert lc["stages"]["state_reached"]["reached"] is True
    assert lc["outcome"]["status"] == "unknown" and lc["unverifiedSuccess"] is True


# ------------------------------------------------------------------ remaining skills


def _evidence(skill: str, post: dict) -> dict:
    job = _admitted(skill, postcondition=post)
    R.finish(job, stamp=2.0)
    return job.to_dict()["lifecycle"]["outcome"]


def test_navigate_terminal_pose_verifies_or_fails():
    ok = _evidence("navigate", {"kind": "navigate", "terminal": {"x": 1.01, "y": 0.0, "yaw": 0.01},
                                "targetX": 1.0, "targetY": 0.0, "targetYaw": 0.0,
                                "positionTol": 0.05, "yawTol": 0.05})
    assert ok["status"] == "verified" and ok["source"] == "navigation_terminal_pose"
    off = _evidence("navigate", {"kind": "navigate", "terminal": {"x": 1.0, "y": 0.30, "yaw": 0.0},
                                 "targetX": 1.0, "targetY": 0.0, "targetYaw": 0.0,
                                 "positionTol": 0.05, "yawTol": 0.05})
    assert off["status"] == "failed" and off["verified"] is False
    assert off["evidence"]["distanceM"] == pytest.approx(0.30, abs=1e-6)


def test_drawer_travel_verifies_open_and_close_and_flags_short_or_wrong_way():
    opened = _evidence("open", {"kind": "drawer", "verb": "opened", "measuredM": 0.14,
                                "plannedM": 0.15, "minTravelM": 0.075})
    assert opened["status"] == "verified" and opened["source"] == "drawer_travel"
    closed = _evidence("close", {"kind": "drawer", "verb": "closed", "measuredM": -0.15,
                                 "plannedM": -0.15, "minTravelM": 0.075})
    assert closed["status"] == "verified"
    short = _evidence("open", {"kind": "drawer", "verb": "opened", "measuredM": 0.03,
                               "plannedM": 0.15, "minTravelM": 0.075})
    assert short["status"] == "failed"
    wrong = _evidence("open", {"kind": "drawer", "verb": "opened", "measuredM": -0.10,
                               "plannedM": 0.15, "minTravelM": 0.075})
    assert wrong["status"] == "failed" and "opposite" in wrong["reason"]


def test_pour_verifies_only_when_tracked_contents_leave_the_container():
    emptied = _evidence("pour", {"kind": "pour", "object": "e:9", "support": "e:2",
                                 "contentsBefore": ["e:5"], "contentsAfter": []})
    assert emptied["status"] == "verified" and emptied["source"] == "pour_contents"
    stayed = _evidence("pour", {"kind": "pour", "object": "e:9", "support": "e:2",
                                "contentsBefore": ["e:5"], "contentsAfter": ["e:5"]})
    assert stayed["status"] == "failed"
    nothing = _evidence("pour", {"kind": "pour", "object": "e:9", "support": "e:2",
                                 "contentsBefore": [], "contentsAfter": []})
    assert nothing["status"] == "unknown"
    nosource = _evidence("pour", {"kind": "pour", "object": "e:9", "support": "e:2",
                                  "contentsBefore": None, "contentsAfter": None})
    assert nosource["status"] == "unknown"


def test_wipe_is_honestly_unknown_without_a_surface_sensor():
    wipe = _evidence("wipe", {"kind": "wipe", "object": "e:3", "support": "e:2",
                              "strokeHalfM": 0.1, "clothHeld": True})
    assert wipe["status"] == "unknown" and wipe["source"] == "wipe_no_surface_sensor"
    assert "camera" in wipe["reason"]


def test_drive_records_terminal_pose_evidence_that_verifies_end_to_end():
    state = {"stamp": 1.0, "odometry": {"x": 1.0, "y": 0.0, "yaw": 0.0},
             "joints": {"lift": 0.6, "reach": 0.1}, "gripper": {"state": "open", "holding": False}}
    executor = SkillExecutor(lambda cmd: None, lambda: state, lambda _t: None)
    executor._turn_to = lambda *a, **kw: None
    executor._translate_to = lambda *a, **kw: None
    job = _admitted("navigate")
    executor._drive(job, [[0.0, 0.0], [1.0, 0.0]], 0.0)
    R.finish(job, stamp=2.0)
    outcome = job.to_dict()["lifecycle"]["outcome"]
    assert outcome["status"] == "verified" and outcome["source"] == "navigation_terminal_pose"


def test_record_drawer_uses_plan_direction_and_reaches_verified():
    executor = SkillExecutor(lambda cmd: None, _state, lambda _t: None)
    job = _admitted("open")
    executor._record_drawer(job, {"drawer": "e:7", "distance": 0.15, "direction": 1.0}, 0.148)
    R.finish(job, stamp=2.0)
    outcome = job.to_dict()["lifecycle"]["outcome"]
    assert outcome["status"] == "verified" and outcome["evidence"]["drawer"] == "e:7"
