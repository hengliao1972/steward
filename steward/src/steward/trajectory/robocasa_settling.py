"""Keep the official RoboCasa verdict while the scene settles under neutral controls."""

import math

import numpy as np


MIN_SECONDS = .25
MAX_SECONDS = 2
STABLE_FRAMES = 3
POSITION_TOL_M = .001
ROTATION_TOL_RAD = math.radians(.5)


def stable(samples, frequency):
    """Require consecutive quiet ticks after a short allowance for delayed motion."""
    return (len(samples) >= max(STABLE_FRAMES, math.ceil(MIN_SECONDS * frequency))
            and all(distance <= POSITION_TOL_M and angle <= ROTATION_TOL_RAD
                    for distance, angle in samples[-STABLE_FRAMES:]))


def motion(data, positions, rotations):
    """Measure the largest translation and rotation of any body since the last control tick."""
    distance = float(np.linalg.norm(data.xpos - positions, axis=1).max())
    # Both signs of a unit quaternion identify the same rotation.
    cosine = float(np.abs(np.sum(data.xquat * rotations, axis=1)).min())
    if not math.isfinite(distance) or not math.isfinite(cosine):
        raise ValueError("Non-finite body pose during RoboCasa settling")
    return distance, 2 * math.acos(min(1., cosine))


class _Verdict:
    """Keep native counters and timestamp at first success until the final exposure is ready."""

    def __init__(self, sink):
        self.sink = sink
        self.first = None

    def write(self, record):
        if self.first is not None:
            return
        if record["success"]:
            self.first = record
        else:
            self.sink.write(record)

    def finish(self, samples, frequency):
        self.sink.write(dict(
            self.first,
            settling_steps=len(samples),
            settling_complete=stable(samples, frequency),
            recorded_steps=self.first["steps"] + len(samples),
        ))

    def failed(self, error):
        """Preserve the first verdict for diagnosis without offering an incomplete recording."""
        self.sink.write(dict(self.first, settling_error=type(error).__name__))


def with_settling(base, episode_over):
    """Adapt the installed PandaOmron port without changing its step loop or scoring function."""

    class SettlingPort(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sink = _Verdict(self.sink)
            self._settling_started = False

        def wait_until(self, until, seconds, wall_timeout):
            # Success can coincide with the requested tick or end the wait early with HTTP 409.
            try:
                stamp = super().wait_until(until, seconds, wall_timeout)
            except episode_over:
                self._finish_motion()
                raise
            if self.success_step is None:
                return stamp
            self._finish_motion()
            return float(self.d.time)

        def _finish_motion(self):
            if self.success_step is None or self._settling_started:
                return
            self._settling_started = True
            self.arm_goal = self.base_goal = None
            try:
                samples = self._settle()
            except Exception as error:
                self.sink.failed(error)
                raise
            self.sink.finish(samples, self.env.control_freq)

        def _settle(self):
            samples = []
            for _ in range(math.ceil(MAX_SECONDS * self.env.control_freq)):
                positions, rotations = self.d.xpos.copy(), self.d.xquat.copy()
                # Zero arm and base deltas preserve the current gripper command.
                action = self._action()
                self.obs, _, _, _ = self.env.step(action)
                samples.append(motion(self.d, positions, rotations))
                if hasattr(self, "recorder"):
                    self._record_step(action.tolist(), settling_motion=samples[-1])
                if self.frame_dt > 0 and self.d.time >= self.next_frame:
                    self._frame()
                if stable(samples, self.env.control_freq):
                    break
            return samples

    return SettlingPort
