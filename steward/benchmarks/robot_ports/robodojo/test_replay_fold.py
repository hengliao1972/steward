"""Cohort and initial conditions for the public garment replay."""
import json

import numpy as np
import pytest

from replay_fold import FIELDS, fitted_layout, targets


def test_targets_verify_frame_alignment_before_replay():
    states = np.arange(306*14, dtype=float).reshape(306, 14)
    h5 = {"additional_info/frequency": np.array(25)}
    for key, stream in zip(FIELDS, np.split(states, [6, 7, 13], axis=1), strict=True):
        h5["state/"+key+"s"] = stream
        h5["action/"+key+"s"] = np.roll(stream, -1, axis=0)
    np.testing.assert_array_equal(targets(h5), states[1:])
    h5["action/"+FIELDS[0]+"s"][4, 0] += 1
    with pytest.raises(ValueError, match="aligned"):
        targets(h5)


def test_fitted_layout_does_not_edit_the_evaluation_template(tmp_path):
    template = tmp_path/"Eval_Layout/RoboDojo/arx_x5/0/fold_clothes_1.json"
    template.parent.mkdir(parents=True)
    item = dict(category_idx=4, default_pos=[0., 0., .2], visual={})
    baseline = dict(Garment=dict(Top_Long=[item]))
    template.write_text(json.dumps(baseline))
    fitted, = fitted_layout(tmp_path)["Garment"]["Top_Long"]
    assert fitted["default_pos"] == [.0093459, -.12748435, .2]
    assert json.loads(template.read_bytes()) == baseline
    item["category_idx"] = 9
    template.write_text(json.dumps(baseline))
    with pytest.raises(ValueError, match="Top_Long"):
        fitted_layout(tmp_path)
