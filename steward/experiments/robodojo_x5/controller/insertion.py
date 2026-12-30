"""Narrow recovery of a fully dispatched X5 insertion in RoboDojo only.

Only a fully measured shortfall can enter staged recovery. Preview the entire
exit trajectory from measured joints before it is allowed to open the hand.
"""

import numpy as np

from .device import check, kin


def checked_feedback(b, arm, reply, old_step):
    check(
        reply.get("ok") is False
        and reply.get("code") == "motion_failed"
        and reply.get("dispatched") is True
        and reply.get("executed") is True
        and reply.get("terminal") is True
        and not reply.get("issues"),
        "thread dispatch not confirmed",
    )
    detail = reply["details"]
    action = detail["result"]
    result = action["result"]
    key = "arm." + arm
    check(
        detail["runtime"] == "spark-robodojo"
        and detail["target"]["kind"] == "simulation"
        and action["request_id"] == reply["request_id"]
        and action["status"] == "failed"
        and not action["superseded"]
        and not action["pause_requested"]
        and action["targets"] == [dict(instance_id=key, capability="move_eef")]
        and action["error"]
        == "target did not reach requested tolerance; inspect measured feedback before replanning"
        and result["completion"] == "not_reached"
        and result["failed_stage"] == "completion"
        and result["ik_success"] is True
        and result["guard_failure"] is None
        and result["target_reached"] is False
        and result["done"] is False
        and result["planned_steps"] == result["executed_steps"] == b.step - old_step > 0,
        "not a completed thread stroke",
    )
    f = result["feedback"][key]
    measured = f["measured"]
    state = b.state()
    check(
        not b.done
        and not state["done"]
        and state["task"] == "hang_mugs_random"
        and state["episode_id"] == b.episode == result["episode_id"] == measured["episode_id"]
        and state["steps"] == b.step
        and state["physics_steps"] == result["simulation_step"] == measured["simulation_step"]
        and f["arm_reached"] is False
        and f["effective_target_gripper"] == 0
        and np.allclose(measured["T_world_tcp"], b.tcp[arm], rtol=0, atol=1e-6)
        and np.allclose(measured["joints_pos"], b.q[arm], rtol=0, atol=1e-6),
        "insertion feedback stale or inconsistent",
    )
    limits = np.asarray(kin.JOINT_LIMITS)
    q = b.q[arm]
    check(
        np.isfinite(q).all()
        and (q >= limits[:, 0] - 1e-5).all()
        and (q <= limits[:, 1] + 1e-5).all()
        and not kin.clearance_violations(arm, q),
        "unsafe measured joints",
    )
    return f


class StrokeBlocked(RuntimeError):
    """A dispatched stroke fell short with valid XR feedback and a stable grip."""

    def __init__(self, report):
        super().__init__("insertion outside recovery limits")
        self.report = report


def completed_stroke(b, arm, reply, old_step, start, gap, goal):
    f = checked_feedback(b, arm, reply, old_step)
    actual = b.tcp[arm]
    planned = (goal[:3, 3] - start[:3, 3]) * 1000
    length = float(np.linalg.norm(planned))
    check(0 < length <= 40, "unexpected insertion length")
    travel = (actual[:3, 3] - start[:3, 3]) * 1000
    progress = float(travel @ planned / length)
    lateral = float(np.linalg.norm(np.cross(travel, planned)) / length)
    error = float(np.linalg.norm(planned - travel))
    angle = float(kin.rotation_error(goal[:3, :3], actual[:3, :3]))
    # Simulation guardrails for a compliant terminal stroke, not for free-space moves.
    check(
        angle < 3
        and abs(error - 1000 * f["position_error_m"]) < 0.1
        and abs(angle - np.degrees(f["orientation_error_rad"])) < 0.1
        and 1.5 < b.gap[arm] < 32
        and abs(b.gap[arm] - gap) < 3,
        "insertion outside recovery limits",
    )
    report = dict(
        request=reply["request_id"],
        plannedMM=length,
        advanceMM=progress,
        lateralMM=lateral,
        positionErrorMM=error,
        rotationErrorDeg=angle,
        gapMM=b.gap[arm],
        xrTargetReached=False,
    )
    if progress < 2 * length / 3:
        raise StrokeBlocked(report)
    check(
        progress <= length + 1 and lateral <= length / 3 and error <= 12,
        "insertion outside recovery limits",
    )
    return report
