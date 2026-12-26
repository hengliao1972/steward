"""Synthetic records exercise local extraction without network or benchmark files."""
import hashlib

import numpy as np
import pytest

import hybrid_reference as hybrid
from replay_hybrid import read_record, run


def test_rejects_wrong_layout_or_bytes_before_parquet_read(tmp_path):
    path = tmp_path / "local.parquet"
    path.write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="layout index"):
        hybrid.load_hybrid(path, 4)
    with pytest.raises(ValueError, match="SHA-256"):
        hybrid.load_hybrid(path, 1)


@pytest.mark.parametrize("bad", [None, "action.control_step", "observation.physics_step", "action.valid"])
def test_one_action_includes_both_reset_and_terminal_states(tmp_path, monkeypatch, bad):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    reset = ([0.]*6 + [1.])*2
    states = [reset, [.25]*14]
    data = {"episode_index": [7, 7], "task_index": [38, 38], "frame_index": [0, 1],
            "observation.control_step": [0, 1], "observation.physics_step": [0, 10],
            "observation.sim_time": [0., .04], "action.control_step": [1, -1],
            "action.valid": [True, False], "observation.native_complete": [False, True],
            "observation.native_success": [False, True], "action": [[.5]*14, [np.nan]*14],
            "observation.state": states, "observation.state_npz": states,
            "action.source": [0, -1], "action.decision_index": [0, -1]}
    if bad:
        data[bad][0] = data[bad][1]
    path = tmp_path / "local.parquet"
    pq.write_table(pa.table(data), path)
    monkeypatch.setitem(hybrid.LAYOUTS, 1, (7, 1, hashlib.sha256(path.read_bytes()).hexdigest()))
    if bad:
        with pytest.raises(ValueError, match="time sequence"):
            hybrid.load_hybrid(path, 1)
        return
    result = hybrid.load_hybrid(path, 1)
    np.testing.assert_array_equal(result["actions"], [[.5]*14])
    np.testing.assert_array_equal(result["states"], states)
    np.testing.assert_array_equal(result["physics_steps"], [0, 10])


def test_replay_checks_numeric_payload_before_initializing_the_backend(tmp_path):
    path = tmp_path / "edited.npz"
    np.savez(path, actions=np.zeros((247, 14)), states=np.zeros((248, 14)), success=np.ones(248))
    with pytest.raises(ValueError, match="Unexpected control record"):
        read_record(path, 1)


def test_replay_compares_next_arm_state_and_limited_commands_through_termination(monkeypatch):
    import replay_hybrid

    class Episode:
        steps = 0
        done = success = False

        def step(self, action):
            assert action["right_arm_joint_state"] == [.2] * 6
            self.steps += 1
            self.done = self.success = True

        def evidence(self):
            return dict(physics_device="npu:0", render_device="npu:0", physics_steps=10, render_frames=0,
                        solver="ascendc-x5-impulses", kernel_sha256="a"*64,
                        view=dict(device="npu:0", raster="ascendc-t2", frames=0))

        def drive_openings(self):
            return np.array([.017, .044])

    backend = Episode()
    backend.engine = backend.world = backend
    monkeypatch.setattr(replay_hybrid, "sample", lambda _: dict(joints=np.array([.3]*6+[0., 0.]+[.1]*6+[0., 0.])))
    states = np.array([[0.]*14, [.3]*6+[.5]+[.1]*6+[1.], [0.]*14])
    report, trace = run(backend, np.full((2, 14), .2), states, True, [-.01, .044])
    assert report["stacked"] and report["controls"] == 1 and report["available"] == 2
    assert report["drive_rms_mm"] == pytest.approx(0)
    assert report["arm_rms_rad"] == 0
    assert trace["joints"].shape == (1, 16)
    with pytest.raises(ValueError, match="fresh"):
        run(backend, np.full((2, 14), .2), states, True, [-.01, .044])
