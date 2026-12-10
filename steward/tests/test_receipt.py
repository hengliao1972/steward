import json
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

from steward.ego.bodies import robot_model
from steward.ego.estimator import Track
from steward.ego.runtime import EgoRuntime, RobotLink
from steward.ego.skills import Job, SkillExecutor
from steward.ego import receipt_log


def test_complete_public_receipt_append_and_disabled(monkeypatch, tmp_path):
    job = Job('job-test', 'seat_screw', 'r', state='failed', started=2., finished=3.,
              postcondition={k: {'value': [False, None, '原因']} for k in (
                  'seatDelivery', 'wristAlignment', 'timeoutCompletion', 'fastenerReturns',
                  'holeProgress', 'completionGate', 'postflipDestination', 'wristRelease')})
    monkeypatch.delenv('STEWARD_RECEIPT_LOG_DIR', raising=False)
    receipt_log.append(job, {}, 10.)
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv('STEWARD_RECEIPT_LOG_DIR', str(tmp_path))
    for _ in range(2):
        receipt_log.append(job, {'params': {'hole': 'selected'}}, 10.)
    rows = [json.loads(s) for s in (tmp_path / f'receipts-{os.getpid()}.jsonl').read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]['receipt'] == job.to_dict()
    assert rows[0]['params'] == {'hole': 'selected'}
    assert rows[0]['simTime'] == {'started': 2., 'finished': 3.}
    monkeypatch.setenv('STEWARD_RECEIPT_LOG_DIR', str(tmp_path / 'missing' / '..' / 'bad'))
    monkeypatch.setattr(receipt_log.Path, 'mkdir', lambda *a, **kw: (_ for _ in ()).throw(OSError('disk full')))
    receipt_log.append(job, {}, 10.)
    assert job.state == 'failed'


@pytest.mark.parametrize('raises', [False, True])
def test_wrapper_logs_after_all_finish_paths(monkeypatch, raises):
    seen=[]
    job=Job('j','look_around','r')
    def run(*args):
        job.postcondition={'finishHook':True}
        if raises: raise RuntimeError('finish failed')
    monkeypatch.setattr(receipt_log,'append',lambda j,r,t:seen.append(j.postcondition.copy()))
    fake=NS(_run_job=run)
    if raises:
        with pytest.raises(RuntimeError): SkillExecutor._run(fake,job,job.skill,{})
    else: SkillExecutor._run(fake,job,job.skill,{})
    assert seen==[{'finishHook':True}]


def receipt_runtime():
    """A runtime with a dead robot link: prediction reads only the hand-seeded belief."""
    rt = EgoRuntime(RobotLink("http://127.0.0.1:1"), robot_model("steward-bot"))

    def track(id_, pos, size=(.08, .06, .04)):
        t = Track(id=id_, category_counts={"box": 1}, pos=np.array(pos, float),
                  var=np.full(3, .01**2), yaw=0, yaw_var=.01, size=np.array(size, float),
                  observations=8, first_seen=0, last_seen=1)
        rt.estimator.tracks[id_] = t
        return t
    return rt, track


def test_predict_resolves_a_merged_target_id_to_the_survivor():
    rt, track = receipt_runtime()
    track("e:91", [.5, .3, .78])
    rt.estimator.merged_into["e:11"] = "e:91"  # perception merged the old pick target away
    receipt = rt.predict("pick", {"target": "e:11"})
    assert receipt["feasible"], receipt["issues"]
    assert receipt["plan"]["target"] == "e:91"


def test_predict_resolves_a_merged_support_id():
    rt, track = receipt_runtime()
    piece = track("e:90", [.55, 0., .78])
    piece.held = True
    rt.estimator.held_id = "e:90"
    track("e:table", [.6, 0., .40], size=(.8, .8, .02))
    rt.estimator.merged_into["e:20"] = "e:table"  # perception merged the old support away
    receipt = rt.predict("place", {"target": "e:90", "on": "e:20"})
    assert receipt["feasible"], receipt["issues"]
    assert receipt["plan"]["support"] == "e:table"


def test_a_drop_without_a_merge_stays_unknown():
    rt, track = receipt_runtime()
    track("e:vanish", [.4, -.4, .78])
    del rt.estimator.tracks["e:vanish"]  # gone for good: no survivor, no alias
    receipt = rt.predict("pick", {"target": "e:vanish"})
    assert not receipt["feasible"]
    assert any("unknown target" in issue for issue in receipt["issues"])


def test_run_resolves_a_merge_that_landed_between_predict_and_run(monkeypatch):
    rt, track = receipt_runtime()
    track("e:91", [.5, .3, .78])
    receipt = rt.predict("pick", {"target": "e:91"})
    assert receipt["feasible"]
    # While the receipt is in flight perception merges its id away; run resolves it again.
    rt.estimator.tracks["e:92"] = rt.estimator.tracks.pop("e:91")
    rt.estimator.merged_into["e:91"] = "e:92"
    captured = {}

    def start(skill, r):
        captured["params"] = r["params"]
        return NS(to_dict=lambda: {"state": "succeeded"})

    monkeypatch.setattr(rt.executor, "start", start)
    rt.run(receipt["id"])
    assert captured["params"]["target"] == "e:92"
